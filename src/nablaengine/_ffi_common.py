"""Shared FFI helper functions used by both nablaengine.jax_ffi and nablaengine.torch_ffi."""
import warnings


def decode_contact_table(con, info, substeps, terrain_sand, to_int32):
    """Decode raw contact output (B, width) into a dict of named arrays/tensors."""
    from nablaengine.engine_common import contact_forces as _cf
    out = _cf.decode(con, info, substeps, terrain_sand)
    out["pair"] = to_int32(out["pair"])
    out["valid"] = out["pair"] >= 0
    return out


def warn_overflow(d, info=None, where="nablaengine", maxcon=None, nefc=None, doc="docs/api.md"):
    """Emit a RuntimeWarning when diagnostic counters report contact or constraint-row capacity overflows."""
    nc, nr = d.get("fwd_contact_overflow_worlds", 0), d.get("fwd_row_overflow_worlds", 0)
    info = info or {}
    maxcon = maxcon or info.get("maxcon", 64)
    nefc = nefc or info.get("nefc", 192)
    if nc or nr:
        warnings.warn(f"{where}: {nc} world-steps exceeded the contact capacity ({maxcon} per world) and {nr} the "
                      f"constraint-row capacity ({nefc}); their extra contacts / rows were dropped, so those worlds miss "
                      f"support and friction forces (e.g. deep interpenetration; init(max_contacts=, max_rows=) raises "
                      f"the capacities). See {doc}, Diagnostics.", RuntimeWarning, stacklevel=4)
    return nc + nr


def capacity_counts(info, where):
    """Extract (contacts_found, rows_needed) from a (B, 6) capacity_diag forward info array/tensor."""
    if len(info.shape) != 2 or info.shape[1] != 6:
        raise ValueError(f"{where}: info of shape {tuple(info.shape)}; the counts need a build with "
                         "init(capacity_diag=True), whose forward info is (B, 6)")
    return info[:, 4], info[:, 5]


def raycast_rotation(rot, alignment, yaw_fn, eye_fn):
    """Resolve raycast alignment ('base', 'yaw', 'world') to a (B, 3, 3) rotation matrix."""
    if alignment == "base":
        return rot
    if alignment == "yaw":
        return yaw_fn(rot)
    if alignment == "world":
        return eye_fn(rot)
    raise ValueError(f"alignment {alignment!r}: 'base', 'yaw' or 'world'")
