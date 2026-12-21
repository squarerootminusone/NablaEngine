"""Check of the backward's float attributes (clamp_soft, cone_mu, impulse_clip) in the float32 and float64 builds.

A DK_FP64=1 build rewrites the engine's CUDA to double, its FFI handlers' float attributes included, so jax_ffi must
pass them as float64 there (it passed np.float32: "Wrong scalar data type: expected F64 but got F32"). On a pusher
and a cube on a plane (pyramidal cone, servos at a force limit), from the same states in both precisions:

  part sur   a contact_surrogate build: exact (clamp_kv 1), the soft clamp (clamp_kv 2), cone_mu 0.01, impulse_clip
             0.02, both with the soft clamp; and the limits that must give the exact gradient: cone_mu 1e-12 and
             impulse_clip 1e12 (a misread attribute breaks them).
  part con   a contact_grad build: a cotangent of the step's contact output (g_contacts), clamp_kv 1 and 2.

  DK_FP64=0 python scripts/forest/fp64_attrs_check.py --part sur --out o/fp32_sur.npz     (also --part con)
  DK_FP64=1 python scripts/forest/fp64_attrs_check.py --part sur --out o/fp64_sur.npz
  python scripts/forest/fp64_attrs_check.py --compare o            (fp64 against fp32, and the limits; JSON)
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

XML = """
<mujoco model="fp64_attrs">
  <option timestep="0.005" cone="pyramidal" iterations="10"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="obj" pos="0 0 0.03">
      <freejoint/>
      <geom name="obj" type="box" size="0.03 0.03 0.03" mass="0.2"/>
    </body>
    <body name="tx" pos="-0.06 0 0.03">
      <joint name="px" type="slide" axis="1 0 0" armature="0.01" damping="0.5"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
      <body name="ty">
        <joint name="py" type="slide" axis="0 1 0" armature="0.01" damping="0.5"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
        <body name="tip">
          <joint name="pz" type="slide" axis="0 0 1" armature="0.01" damping="0.5"/>
          <geom name="tip" type="sphere" size="0.02" mass="0.1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <pair geom1="floor" geom2="obj" condim="3" friction="0.6 0.6 0.005 0.0001 0.0001"/>
    <pair geom1="tip" geom2="obj" condim="3" friction="0.6 0.6 0.005 0.0001 0.0001"/>
  </contact>
  <actuator>
    <position joint="px" kp="500" kv="20" forcelimited="true" forcerange="-2 2"/>
    <position joint="py" kp="500" kv="20" forcelimited="true" forcerange="-2 2"/>
    <position joint="pz" kp="500" kv="20" forcelimited="true" forcerange="-4 4"/>
  </actuator>
</mujoco>
"""
B, SUBSTEPS, WARMUP = 64, 4, 10
EXACT = dict(clamp_kv=1, normal=0)
MODES = {
    "sur": {"exact": EXACT, "soft": dict(clamp_kv=2, normal=0), "cone_mu": dict(EXACT, cone_mu=0.01),
            "impulse_clip": dict(EXACT, impulse_clip=0.02), "cone_mu+soft": dict(clamp_kv=2, normal=0, cone_mu=0.01),
            "clip+soft": dict(clamp_kv=2, normal=0, impulse_clip=0.02),
            "cone_mu_1e-12": dict(EXACT, cone_mu=1e-12), "impulse_clip_1e12": dict(EXACT, impulse_clip=1e12)},
    "con": {"g_contacts": EXACT, "g_contacts+soft": dict(clamp_kv=2, normal=0)},
}


def states():
    """B states (float64): the cube resting on the plane, the pusher touching it from -x, pushing on."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(XML)
    rng = np.random.default_rng(0)
    q = np.tile(m.qpos0, (B, 1))
    q[:, 0:2] += rng.uniform(-0.002, 0.002, (B, 2))
    q[:, 2] = 0.0299
    q[:, 7] = rng.uniform(0.008, 0.012, B)            # px: the tip's surface at the cube's face
    q[:, 8] = rng.uniform(-0.01, 0.01, B)
    v = np.zeros((B, m.nv))
    v[:, 6] = rng.uniform(0.0, 0.2, B)
    u = np.stack([rng.uniform(0.02, 0.06, B), rng.uniform(-0.02, 0.02, B), rng.uniform(-0.01, 0.0, B)], 1)
    return m, q, v, u


def run(part, out):
    import jax
    from nablaengine import jax_ffi
    rd = jax_ffi.real_dtype()
    if rd == np.float64:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    m, q, v, u = states()
    info = jax_ffi.init(model=m, foot_pairs=[], **({"contact_surrogate": True} if part == "sur" else {"contact_grad": True}))
    cw = int(info.get("com_words", 3))
    A = lambda x: jnp.asarray(np.asarray(x, rd))
    fr, com = jnp.ones((B,), rd), jnp.zeros((B, cw), rd)
    qj, vj, wj, uj = A(q), A(v), A(np.zeros((B, m.nv))), A(u)
    for _ in range(WARMUP):                                # into contact (no tape)
        qj, vj, wj = jax_ffi.forward(qj, vj, wj, uj, fr, com, iterations=10, substeps=SUBSTEPS)[:3]
    rng = np.random.default_rng(1)
    gq, gv = A(rng.standard_normal((B, m.nq))), A(rng.standard_normal((B, m.nv)))
    con = part == "con"
    r = jax_ffi.forward(qj, vj, wj, uj, fr, com, iterations=10, substeps=SUBSTEPS, tape=True, contacts=con)
    tape = r[-1]
    res = dict(q1=np.asarray(r[0], np.float64), v1=np.asarray(r[1], np.float64),
               ncon=np.asarray(r[3])[:, 1], dtype=np.array(np.dtype(rd).name))
    gc = A(rng.standard_normal(r[4].shape)) if con else None
    errors = {}
    for name, kw in MODES[part].items():
        try:
            extra = dict(ctrl=uj) if kw.get("clamp_kv") == 2 else {}
            if con:
                extra["g_contacts"] = gc
            b = jax_ffi.backward(tape, fr, com, gq, gv, substeps=SUBSTEPS, **kw, **extra)
            res[f"g_{name}"] = np.concatenate([np.asarray(x, np.float64) for x in b[:3]], 1)
        except Exception:  # noqa: BLE001 (the other modes still run)
            errors[name] = traceback.format_exc()[-1500:]
    res["errors"] = np.array(json.dumps(errors))
    np.savez(out, **res)
    print(json.dumps(dict(part=part, dtype=np.dtype(rd).name, contacts_p50=float(np.median(res["ncon"])),
                          modes_ok=[k for k in MODES[part] if f"g_{k}" in res], errors=list(errors))))
    return 0 if not errors else 1


def rel(a, b):
    """Per world |a - b| / |b| (2-norm over the gradient), median and max."""
    e = np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-300)
    return [float(np.median(e)), float(e.max())]


def compare(d):
    d, doc, ok = Path(d), {}, True
    for part in MODES:
        Z = {p: dict(np.load(d / f"{p}_{part}.npz")) for p in ("fp32", "fp64") if (d / f"{p}_{part}.npz").exists()}
        for p, z in Z.items():
            doc[f"{p}_{part}_errors"] = json.loads(str(z["errors"]))
            ok &= not doc[f"{p}_{part}_errors"]
        if len(Z) < 2:
            doc[f"{part}_missing"] = sorted(set(("fp32", "fp64")) - set(Z))
            ok = False
            continue
        a, b = Z["fp64"], Z["fp32"]
        doc[f"{part}_contacts_p50"] = float(np.median(a["ncon"]))
        doc[f"{part}_forward_fp64_vs_fp32"] = rel(np.concatenate([a["q1"], a["v1"]], 1),
                                                 np.concatenate([b["q1"], b["v1"]], 1))
        for k in MODES[part]:
            if f"g_{k}" in a and f"g_{k}" in b:
                doc[f"{part}_{k}_fp64_vs_fp32"] = rel(a[f"g_{k}"], b[f"g_{k}"])
        if part == "sur":
            for p, z in Z.items():
                for k in ("cone_mu_1e-12", "impulse_clip_1e12", "cone_mu", "impulse_clip"):
                    if f"g_{k}" in z:
                        doc[f"{p}_{k}_vs_exact"] = rel(z[f"g_{k}"], z["g_exact"])
            # the limits reproduce the exact gradient (median over the worlds: a row with |J a - aref| below
            # ~sqrt(cone_mu) still gets a weight between 0 and 1); the real surrogates change it
            for p in Z:
                lim = max(doc.get(f"{p}_cone_mu_1e-12_vs_exact", [1, 1])[0], doc.get(f"{p}_impulse_clip_1e12_vs_exact", [1, 1])[0])
                doc[f"{p}_limits_exact"] = bool(lim < (1e-4 if p == "fp32" else 1e-9))
                doc[f"{p}_surrogates_differ"] = bool(doc.get(f"{p}_cone_mu_vs_exact", [0, 0])[0] > 1e-6)
                ok &= doc[f"{p}_limits_exact"] and doc[f"{p}_surrogates_differ"]
    doc["all_pass"] = bool(ok)
    print(json.dumps(doc, indent=1))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=sorted(MODES))
    ap.add_argument("--out")
    ap.add_argument("--compare")
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare)
    return run(a.part, a.out)


if __name__ == "__main__":
    sys.exit(main())
