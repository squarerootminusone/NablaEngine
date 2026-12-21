"""NablaEngine through its JAX FFI (nablaengine.jax_ffi), float32: H calls of jax_ffi.step (one substep each) in a
lax.scan; the gradient through the engine's own adjoint (its custom VJP). The MJCF goes through the engine's converter
(nablaengine.envs.convert.to_engine: the arm's base and the hand welded to link 7 fused into their parents, the
contype / conaffinity contacts written as explicit pairs; the same physics, the same joint and actuator order). Run in
the parity environment (parity/clariden/env.sh) with DK_FP64=0. NABLA_CLAMP_KV=1: the exact adjoint for servos at
their force limit (jax_ffi's clamp_kv=1, built as a second adjoint variant); the default, clamp_kv=0, keeps their
-kv term, as MuJoCo Warp's adjoint does (docs/api.md)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def main(a):
    import jax
    import jax.numpy as jnp
    import mujoco
    from nablaengine import jax_ffi
    from nablaengine.envs.convert import to_engine
    assert os.environ.get("DK_FP64") == "0", "set DK_FP64=0 (float32)"
    B = a.worlds
    t0 = time.perf_counter()
    conv = to_engine(common.XML.read_text())
    m = conv.model
    convert_s = time.perf_counter() - t0
    kv = int(os.environ.get("NABLA_CLAMP_KV", "0"))
    fv = tuple(jax_ffi.FWD_VARIANT)                     # build only the adjoints used (as parity/hoi/engine.py)
    jax_ffi.VARIANTS = (fv,) if kv == fv[0] else (fv, (kv, fv[1]))
    t0 = time.perf_counter()
    info = jax_ffi.init(model=m, foot_pairs=[])
    build_s = time.perf_counter() - t0
    R = np.float32
    st = common.states(B)
    q, v = jnp.asarray(st["qpos"], R), jnp.asarray(st["qvel"], R)
    w = np.zeros((B, jax_ffi.warm_words()), R)
    w[:, :m.nv] = st["warm"]
    w = jnp.asarray(w)
    U = jnp.asarray(common.controls(m, st["ctrl"]), R)
    fr, com = jnp.ones((B,), R), jnp.zeros((B, int(info.get("com_words", 3))), R)
    it, z = int(m.opt.iterations), common.tool_z(m)

    def roll(q, v, w, U):
        def body(c, u):
            return tuple(jax_ffi.step(*c, u, fr, com, substeps=1, iterations=it, clamp_kv=kv)[:3]), None
        return jax.lax.scan(body, (q, v, w), U)[0][:2]

    def loss(U, q, v, w):
        q1, v1 = roll(q, v, w, U)
        return jnp.sum(q1[:, z]) + 1e-3 * jnp.sum(v1 ** 2)

    f = jax.jit(roll) if a.mode == "fwd" else jax.jit(jax.value_and_grad(loss))
    call = (lambda: f(q, v, w, U)) if a.mode == "fwd" else (lambda: f(U, q, v, w))
    first, per, ts = common.timeit(call, jax.block_until_ready, min_s=a.min_s)
    out = call()
    fin = bool(np.all(np.isfinite(np.asarray(out[0] if a.mode == "fwd" else out[1]))))
    extra = dict(finite=fin, build_s=build_s, convert_s=convert_s, npair=int(m.npair), engine=info.get("engine"), maxcon=info.get("maxcon"),
                 engine_commit=os.environ.get("ENGINE_SHA"), jax=jax.__version__, iterations=it, clamp_kv=kv,
                 peak_bytes=jax.devices()[0].memory_stats().get("peak_bytes_in_use"),
                 switches={k: v for k, v in os.environ.items() if k.startswith("DK_") and k != "DK_CACHE_DIR"})
    if a.mode == "fwd":
        extra.update(common.plausible(np.asarray(out[0])[:, z], st["qpos"][:, z]))
    else:
        extra["grad_abs_mean"] = float(np.mean(np.abs(np.asarray(out[1]))))
        common.dump(a.dump, np.asarray(out[1]))
    print("diagnostics", jax_ffi.read_diagnostics(reset=True) if hasattr(jax_ffi, "read_diagnostics") else None)
    common.record(a.out, "NablaEngine", a.mode, B, first, per, ts, **extra)


if __name__ == "__main__":
    a = common.args()
    try:
        main(a)
    except Exception as e:
        import traceback
        traceback.print_exc()
        common.fail(a.out, "NablaEngine", a.mode, a.worlds, e)
