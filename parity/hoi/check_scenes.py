"""Build every scene of a stage in MuJoCo and report what the forest engine's model check says, without compiling.

  python -m hoi.check_scenes --stage 2
"""
import argparse

import mujoco
import numpy as np

from . import scenes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, required=True)
    p.add_argument("--match", default="")
    a = p.parse_args()
    from nablaengine.model import capability
    bad = 0
    for name in scenes.names(a.stage):
        if a.match not in name:
            continue
        try:
            sc = scenes.get(name)
            m = mujoco.MjModel.from_xml_string(sc.xml)
            mujoco.MjModel.from_xml_string(sc.viz_xml)
            assert sc.qpos0.shape[1] == m.nq and sc.qvel0.shape[1] == m.nv and sc.ctrl.shape[2] == m.nu, "state layout"
            assert np.isfinite(sc.qpos0).all() and np.isfinite(sc.ctrl).all()
            try:
                rep = capability.check_forest(m)
                issues = [] if rep.ok() else rep.codes("error")
                warn = rep.codes("warn")
            except Exception as e:  # the check raises on an unsupported model
                issues, warn = [str(e)[:300]], []
            z = [float(sc.qpos0[:, 7 * i + 2].mean()) for i in range(len(sc.obj_bodies))]
            print(f"{name:28s} nq {m.nq:2d} nv {m.nv:2d} nu {m.nu} pairs {m.npair:2d} rest z {np.round(z, 3).tolist()} "
                  f"engine check: {issues if issues else 'ok'} warnings {warn}", flush=True)
            bad += bool(issues)
        except Exception as e:
            bad += 1
            print(f"{name:28s} ERROR {type(e).__name__}: {str(e)[:300]}", flush=True)
    print("problems:", bad)


if __name__ == "__main__":
    main()
