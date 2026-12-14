"""Fingerprints of built scenes, to show that a code change leaves them as they were: python -m hoi.scene_hash
--stage 4 5 [--jobs N]. One line per scene: the SHA-256 of its MJCF text and of its start states and controls."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import scenes


def one(n):
    sc = scenes.get(n)
    h = hashlib.sha256(sc.xml.encode()).hexdigest()[:16]
    a = hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes() for x in (sc.qpos0, sc.qvel0, sc.ctrl))).hexdigest()[:16]
    return f"{n} xml {h} arrays {a}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, nargs="+")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    names = [n for s in a.stage for n in scenes.names(s)]
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(one, names):
            print(r, flush=True)
