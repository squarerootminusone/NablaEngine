"""Stage 14 scenes: held grasps. Every earlier scene replays the retargeted targets, and in those the hand mostly loses
the object before GRAB lifts it, so no scene had a hand holding a lifted object against gravity. Here each GRAB scene
keeps the 8 windows in which GRAB's object rises, with the controls the sampling MPC (hoi/mpc5.py: planned in the
engine, closed loop on float64 MuJoCo C, orientation 0.01 and contact guidance) found for them: the object is carried
through the air by several fingers at once, the thumb opposing them, for most of the clip. The controls are stored in
data14 (the MPC's output, 13 Dec)."""
import dataclasses
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parents[2] / "data" / "data14"
TAG = "_mj256_g0.01_k"
SOURCES = {   # stage 14 name: (source scene, words)
    "s14_held_mug": ("s5_grab_mug", "the mug"),
    "s14_held_phone": ("s5_grab_phone", "the phone"),
    "s14_held_hammer": ("s5_grab_hammer", "the hammer"),
    "s14_held_stapler": ("s5_grab_stapler", "the stapler"),
    "s14_held_clutter4_phone": ("s12_clutter4_phone", "the phone among four more objects"),
    "s14_held_tilt5_clutter4_phone": ("s13_tilt5_clutter4_phone", "the phone among four more objects on a 5 degree tilted table"),
    "s14_held_plank_clutter4_mug": ("s13_plank_clutter4_mug", "the mug among four more objects on a half-boarded table"),
    "s14_held_tilt10_clutter5_phone": ("s13_tilt10_clutter5_phone", "the phone among five more objects on a 10 degree tilted table"),
}


def _data14_file(fname):
    p = HERE / fname
    if p.is_file():
        return p
    from nablaengine.data import assets as _assets
    return _assets.resolve(f"parity/data/data14/{fname}", pack="parity-data14")


def held_scene(name, source, words):
    from ... import scenes
    sc = scenes.registry()[source]()
    res = json.loads(_data14_file(f"{source}{TAG}.mpc.json").read_text())
    C = np.load(_data14_file(f"{source}{TAG}.mpc_ctrl.npy"))
    wins = [int(b) for b in res["wins"]]
    assert C.shape == (sc.ctrl.shape[0], len(wins), sc.ctrl.shape[2]), (C.shape, sc.ctrl.shape)
    held = sum(r["track"] < 0.05 for r in res["tracked"])
    grasped = sum(bool(r.get("grasped")) for r in res["tracked"])
    meta = dict(sc.meta, source=source, windows=wins, held=held, grasped=grasped,
                clips=[sc.meta["clips"][b] for b in wins] if "clips" in sc.meta else None,
                starts=[sc.meta["starts"][b] for b in wins] if "starts" in sc.meta else None,
                obj_shift=[sc.meta["obj_shift"][b] for b in wins] if "obj_shift" in sc.meta else None)
    return dataclasses.replace(
        sc, name=name, stage=14,
        what=(f"Shadow hand holds and carries {words} with the sampling MPC's controls (8 lift windows; in MuJoCo C "
              f"{held} held within 5 cm of GRAB's object, {grasped} grasped with the thumb opposing)"),
        qpos0=sc.qpos0[wins].copy(), qvel0=sc.qvel0[wins].copy(), ctrl=C.astype(np.float32), meta=meta)


def stage14():
    return {n: (lambda n=n, s=s, w=w: held_scene(n, s, w)) for n, (s, w) in SOURCES.items()}
