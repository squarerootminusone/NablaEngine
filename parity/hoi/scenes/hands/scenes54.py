"""Step 54: smooth surfaces. The two-hand G1 with one exact surface per hand part, holding or lifting a scanned tool, from
states a trained policy visited. MuJoCo C gets the same contact routine (hoi.surfaces), so the step after the contacts and
the engine's derivatives are what is compared. Each file of $HOI_SURF_SCENES holds one scene: its MJCF, start states and
controls (tools: mkscene.py). The training scenes keep a fused link's own inverse weight in a custom numeric that only the
engine reads (nablaengine.model.invweight); it is dropped here, so that both solve the same problem."""
import os
import re
from pathlib import Path

import numpy as np

from .. import Scene


def _load(path):
    import mujoco
    from hoi import surfaces
    with np.load(path) as z:
        xml, q, v, c, what, sub = str(z["xml"]), z["qpos0"], z["qvel0"], z["ctrl"], str(z["what"]), int(z["substeps"])
    xml = re.sub(r'<numeric name="nablaengine_geom_invweight"[^>]*/>', "", xml)
    meta = {"surfaces": surfaces.install(mujoco.MjModel.from_xml_string(xml))} if "nablaengine_surface_" in xml else {}
    return Scene(f"s54_{path.stem}", 54, what, xml, xml, q, v, c, sub, meta=meta)


def stage54():
    d = os.environ.get("HOI_SURF_SCENES")
    return {f"s54_{p.stem}": (lambda p=p: _load(p)) for p in sorted(Path(d).glob("*.npz"))} if d else {}
