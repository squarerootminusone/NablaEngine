"""Stage 45 scenes: two-hand G1 pick-ups that hold. Step 43's worlds (OMOMO G1-Inspire pick-ups, stiff contact, arm
servos 10 times stiffer) with the servo targets that hoi.mpc43's sampling planner found for them (planned in
NablaEngine, committed in float64 MuJoCo C), replayed open loop. Only worlds whose planned targets exist are kept;
$HOI_MPC43 is the planner's output directory."""
import dataclasses
import json
import os
from pathlib import Path

import numpy as np

from .scenes43 import WINDOWS

MPC = Path(os.environ.get("HOI_MPC43", (os.environ.get("SCRATCH") or os.path.expandvars("/iopsstor/scratch/cscs/$USER")) + "/nabla-hoi-20261209/out/mpc43"))


def _make(obj, base=None, name=None, stage=45):
    """base (step 46): another build of the step-43 scene (same worlds, actuators and geoms) to replay the targets in."""
    from . import scenes
    if base is None:
        base = scenes.registry()[f"s43_g1_{obj}_pickup"]()   # (all worlds: scenes.get would keep only $HOI_WORLDS)
    worlds, ctrl, held = [], [], []
    for f in sorted(MPC.glob(f"s43_g1_{obj}_pickup.w*.mpc.json"), key=lambda p: int(p.name.split(".w")[1].split("-")[0])):
        r = json.loads(f.read_text())
        C = np.load(f.with_name(f.name.replace(".mpc.json", ".ctrl.npy")))
        worlds += r["worlds"]
        ctrl.append(C)
        held += [x["held"] for x in r["planned"]]
    if not worlds:
        raise FileNotFoundError(f"no planned targets for {obj} in {MPC}")
    w = np.asarray(worlds)
    U = np.concatenate(ctrl, 1).astype(np.float32)
    meta = dict(base.meta, planned=True, mpc_dir=str(MPC), worlds_of_43=[int(x) for x in w],
                held_planned=int(sum(held)), clips=[base.meta["clips"][i] for i in w],
                starts=[base.meta["starts"][i] for i in w])
    return dataclasses.replace(
        base, name=name or f"s45_g1_{obj}_pickup_planned", stage=stage, qpos0=base.qpos0[w], qvel0=base.qvel0[w], ctrl=U,
        what=base.what.replace("(OMOMO clips, pelvis on the servo base)",
                               "(OMOMO clips, pelvis on the servo base; arm and finger targets from a sampling planner)"),
        meta=meta)


def stage45():
    return {f"s45_g1_{o}_pickup_planned": (lambda o=o: _make(o)) for o in WINDOWS}
