"""A cache of the MuJoCo C side of a check, which does not depend on the engine under test.

hoi.validate's reference (two rollouts and six one-step passes) and hoi.gradcheck's central differences are most of a
scene's CPU time and come out the same for every engine commit. With $HOI_REF_CACHE set to a directory they are
stored there once per key and loaded after; unset, nothing changes.

The key hashes everything the arrays are made from: the compiled model (MuJoCo's binary model, so the CLI options and
every scene env var that ends up in the model), the scene's xml text and meta, the start states and controls (worlds,
windows), the inputs the caller passes (states, directions, nudge, seeds), the MuJoCo and NumPy versions, the text of
mjc.py and the source of the function that computes the arrays.
"""
import hashlib
import inspect
import json
import os
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from . import mjc


def _canon(o):
    """JSON stand-in for what json cannot write: arrays by their bytes' hash."""
    if isinstance(o, np.ndarray):
        return ["ndarray", str(o.dtype), list(o.shape), hashlib.sha256(np.ascontiguousarray(o).tobytes()).hexdigest()]
    if isinstance(o, (np.integer, np.floating, np.bool_)):
        return o.item()
    return repr(o)


def model_bytes(m):
    buf = np.zeros(mujoco.mj_sizeModel(m), np.uint8)
    mujoco.mj_saveModel(m, None, buf)
    return buf.tobytes()


def key(fn, models, sc, **inputs):
    """The cache key of fn's output for these models (MjModel), scene and inputs (arrays or json-able values)."""
    h = hashlib.sha256()
    for m in models:
        h.update(model_bytes(m))
    h.update(sc.xml.encode())
    h.update(json.dumps(sc.meta, sort_keys=True, default=_canon).encode())
    for a in (sc.qpos0, sc.qvel0, sc.ctrl):
        a = np.asarray(a)
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(json.dumps(dict(substeps=sc.substeps), default=_canon).encode())
    for k in sorted(inputs):
        v = inputs[k]
        h.update(k.encode())
        h.update(json.dumps(_canon(np.asarray(v)) if isinstance(v, np.ndarray) else v, sort_keys=True,
                            default=_canon).encode())
    h.update(f"mujoco {mujoco.__version__} numpy {np.__version__}".encode())
    h.update(Path(mjc.__file__).read_bytes())
    h.update(inspect.getsource(fn).encode())
    return h.hexdigest()[:40]


def cached(kind, k, compute):
    """compute() -> {name: {field: array}}, from $HOI_REF_CACHE/<kind>/<k>.npz when it is there. Returns (value, hit)."""
    d = os.environ.get("HOI_REF_CACHE")
    if not d:
        return compute(), False
    p = Path(d) / kind / f"{k}.npz"
    if p.exists():
        try:
            out = {}
            with np.load(p, allow_pickle=False) as z:
                for f in z.files:
                    a, b = f.split("/", 1)
                    out.setdefault(a, {})[b] = z[f]
            return out, True
        except Exception as e:   # a damaged file: recompute and replace it
            print(f"refcache: {p} unreadable ({e}), recomputing", flush=True)
    out = compute()
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{k}.", suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **{f"{a}/{b}": np.asarray(x) for a, g in out.items() for b, x in g.items()})
        os.replace(tmp, p)   # atomic: several scenes of a node may write the same key at once
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return out, False
