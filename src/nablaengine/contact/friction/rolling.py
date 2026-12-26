"""Rolling friction (condim-6 contact pairs), pyramidal and elliptic cone: what a build with them does not take.

A condim-6 contact is a condim-4 contact (n, t1, t2 on the contact's relative velocity, the spin about n on its relative
angular velocity) with two more friction directions: the relative angular velocity about t1 and t2, times the rolling
friction (m). The kernel text has them under #if HAS_CONDIM6 (step._dim_header): pyramid rows n +- mur r_t after the
spin rows (10 per contact), or two more elliptic rows (6 per contact). Builds without a condim-6 pair are unchanged."""
from nablaengine.engine.forward.step import has_rolling


def problems(m):
    """Reasons the condim-6 pairs of model m are refused (empty: none, or supported)."""
    return [f"pair {p}: two rolling frictions {m.pair_friction[p, 3]:g}, {m.pair_friction[p, 4]:g} (one per pair)"
            for p in range(m.npair) if int(m.pair_dim[p]) == 6 and m.pair_friction[p, 3] != m.pair_friction[p, 4]]


def check(m, terrain=None, surrogate=False):
    """ValueError where the condim-6 pairs of model m do not fit the build (noslip: noslip.problems, foot_wrench:
    contact_forces.check)."""
    if not has_rolling(m):
        return
    from nablaengine.components.bodies import deformable
    from nablaengine.contact.friction import anchor
    bad = problems(m) + [k for k, v in (
        ("not with TerrainConfig.objects (the slots' angular velocity about the tangents)",
         terrain is not None and int(terrain[0].objects) > 0),
        ("not with contact_surrogate", surrogate), ("not with DK_ANCHOR (friction anchors)", anchor.enabled()),
        ("not with deformable objects (dent_modes, dent_law)", deformable.active(m))) if v]
    if bad:
        raise ValueError(f"condim-6 pairs (rolling friction): {'; '.join(bad[:4])}")
