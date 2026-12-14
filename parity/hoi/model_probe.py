"""What a MuJoCo model contains and what NablaEngine's forest engine says about it, without building the engine.

  python -m hoi.model_probe path/to/model.xml [--convert]
"""
import argparse
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np


def describe(m):
    G = mujoco.mjtGeom
    tn = {int(v): k[7:].lower() for k, v in G.__members__.items() if k.startswith("mjGEOM_")}
    col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    print(f"nq {m.nq} nv {m.nv} nu {m.nu} nbody {m.nbody} ngeom {m.ngeom} (colliding {len(col)}) npair {m.npair} "
          f"ntendon {m.ntendon} neq {m.neq} nmocap {m.nmocap} nmesh {m.nmesh}")
    print("colliding geom types:", dict(Counter(tn[int(m.geom_type[g])] for g in col)))
    print("pair types:", dict(Counter(tuple(sorted((tn[int(m.geom_type[m.pair_geom1[p]])], tn[int(m.geom_type[m.pair_geom2[p]])])))
                                      for p in range(m.npair))))
    print("joint types:", dict(Counter(int(t) for t in m.jnt_type)), "(0 free, 1 ball, 2 slide, 3 hinge)")
    print("equality types:", dict(Counter(int(t) for t in m.eq_type)), "tendon limited:", int(np.asarray(m.tendon_limited).sum()))
    print("actuator gain/bias/dyn types:", dict(Counter((int(a), int(b), int(c)) for a, b, c in
                                                        zip(m.actuator_gaintype, m.actuator_biastype, m.actuator_dyntype))),
          "transmission:", dict(Counter(int(t) for t in m.actuator_trntype)))
    o = m.opt
    print(f"timestep {o.timestep} integrator {int(o.integrator)} cone {int(o.cone)} impratio {o.impratio} solver {int(o.solver)} "
          f"iterations {o.iterations} noslip {o.noslip_iterations} disableflags {int(o.disableflags)} enableflags {int(o.enableflags)}")
    if m.nmesh:
        nv = [int(m.mesh_vertnum[i]) for i in range(m.nmesh)]
        print(f"mesh vertices: min {min(nv)} median {int(np.median(nv))} max {max(nv)}")
    print(f"body masses: min {m.body_mass[1:].min():.4g} max {m.body_mass[1:].max():.4g} total {m.body_mass.sum():.4g} kg")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("xml")
    p.add_argument("--convert", action="store_true")
    a = p.parse_args()
    from nablaengine.model import capability
    path = Path(a.xml).resolve()
    m = mujoco.MjModel.from_xml_path(str(path))
    describe(m)
    rep = capability.check_forest(m)
    print("forest engine check of the model as it is:", rep.summary())
    print(rep.table())
    if a.convert:
        from nablaengine.envs import convert
        import os
        os.chdir(path.parent)
        try:
            c = convert.to_engine(path.read_text())
        except Exception as e:
            print("convert.to_engine failed:", type(e).__name__, str(e)[:600])
            return
        print("\nconverted:")
        describe(c.model)
        for n in c.notes:
            print("  note:", str(n)[:300])
        rep = capability.check_forest(c.model)
        print("forest engine check of the converted model:", rep.summary())
        print(rep.table())


if __name__ == "__main__":
    main()
