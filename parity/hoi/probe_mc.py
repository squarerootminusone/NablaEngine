"""Does the engine's forward launch for a scene at a given contact buffer? python -m hoi.probe_mc SCENE MAXCON:
builds the engine (DK_FP64 as set) and takes one control step from the scene's start states."""
import sys
import time

import mujoco
import numpy as np

from . import scenes
from .engine import Engine

name, mc = sys.argv[1], int(sys.argv[2])
sc = scenes.get(name)
m = mujoco.MjModel.from_xml_string(sc.xml)
t0 = time.time()
try:
    from .engine import post_shared
    post_shared(sc, m)
    eng = Engine(m, sc.substeps, max_contacts=mc)
    q, v = sc.qpos0.astype(np.float32), sc.qvel0.astype(np.float32)
    r = eng.one_step(q, v, np.zeros_like(v), sc.ctrl[0])
    print(f"PROBE {name} maxcon {mc}: ok in {time.time() - t0:.0f} s, nv {eng.info.get('nv')} sizeof_sim {eng.info.get('sizeof_sim')} nefc {eng.info.get('nefc')}", flush=True)
except Exception as e:   # noqa: BLE001
    inf = getattr(locals().get("eng"), "info", {}) or {}
    print(f"PROBE {name} maxcon {mc}: {type(e).__name__} {str(e)[:200]} | nv {inf.get('nv')} sizeof_sim "
          f"{inf.get('sizeof_sim')} nefc {inf.get('nefc')} forward {inf.get('forward')}", flush=True)
