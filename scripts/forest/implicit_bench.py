"""Stage 4 GPU throughput benchmark: Implicit Penalty Contact vs MuJoCo baseline in NablaEngine.

Benchmarks forward-only and forward+backward (1-step and 32-step BPTT rollout) per control step at B = 1024 / 2048
worlds on a P2P Sharpa + iiwa14 + tool model (from --mjb) or the bundled G1 / synthetic pinch model.

Run one configuration per process (NablaEngine keeps one compiled library per process), e.g. across all 4 GPUs:
  CUDA_VISIBLE_DEVICES=0 python scripts/forest/implicit_bench.py --mode mujoco --mjb ...
  CUDA_VISIBLE_DEVICES=1 python scripts/forest/implicit_bench.py --mode impl_lu --mjb ...
  CUDA_VISIBLE_DEVICES=2 python scripts/forest/implicit_bench.py --mode impl_dc1 --mjb ...
  CUDA_VISIBLE_DEVICES=3 python scripts/forest/implicit_bench.py --mode impl_sym --mjb ...
"""
import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from nablaengine import engines, fixtures, jax_ffi
from nablaengine.implicit import ImplicitContact

jax_ffi.VARIANTS = ((0, 3),)  # only build the benchmarked variant (matches bench_nabla.py)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("mujoco", "mujoco_ell", "impl_lu", "impl_dc1", "impl_sym", "impl_lu_6ms"))
    ap.add_argument("--xml", default="", help="Path to MJCF XML converted via to_engine()")
    ap.add_argument("--mjb", default="", help="Path to MuJoCo .mjb (default: bundled G1 routed to forest)")
    ap.add_argument("--record", default="", help="Optional record.npz to sample realistic in-contact states from")
    ap.add_argument("--K", type=int, default=0)
    ap.add_argument("--worlds", type=int, nargs="+", default=[1024, 2048])
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.xml:
        from nablaengine.envs.convert import to_engine
        m = to_engine(Path(args.xml).read_text()).model
        fp = []
    elif args.mjb:
        m = mujoco.MjModel.from_binary_path(args.mjb)
        fp = []
    else:
        m, mt = fixtures.load_model(fixtures.fixtures_dir(), check=None)
        fp = mt["foot_pairs"]
        engines.prefer_forest(m)

    if args.mode == "mujoco":
        m.opt.timestep = 0.02 / 3.0
        m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        contact, nsub, iters = "mujoco", 3, 10
    elif args.mode == "mujoco_ell":
        m.opt.timestep = 0.02 / 3.0
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        contact, nsub, iters = "mujoco", 3, 10
    elif args.mode == "impl_lu":
        m.opt.timestep = 0.02
        contact, nsub, iters = ImplicitContact(couple="lu"), 1, 4
    elif args.mode == "impl_dc1":
        m.opt.timestep = 0.02
        contact, nsub, iters = ImplicitContact(couple="dc1"), 1, 4
    elif args.mode == "impl_sym":
        m.opt.timestep = 0.02
        contact, nsub, iters = ImplicitContact(couple="sym"), 1, 4
    elif args.mode == "impl_lu_6ms":
        m.opt.timestep = 0.02 / 3.0
        contact, nsub, iters = ImplicitContact(couple="lu"), 3, 2

    t_build = time.perf_counter()
    info = jax_ffi.init(model=m, foot_pairs=fp, contact=contact)
    build_s = time.perf_counter() - t_build
    print(f"[{args.mode}] built={info['built']} ({build_s:.1f}s) engine={info['engine']} nv={m.nv} npair={m.npair} "
          f"maxcon={info['maxcon']} rec_words={info['rec_words']} warm_words={jax_ffi.warm_words()} "
          f"sizeof_sim={info['sizeof_sim']} nsub={nsub} iters={iters}", flush=True)

    if args.record and Path(args.record).exists():
        z = np.load(args.record)
        Q_src = (z["qpos"][:, args.K] if z["qpos"].ndim == 3 else z["qpos"]).astype(np.float32)
        V_src = (z["qvel"][:, args.K] if z["qvel"].ndim == 3 else z["qvel"]).astype(np.float32)
        C_src = (z["ctrl"][:, args.K] if z["ctrl"].ndim == 3 else z["ctrl"]).astype(np.float32)
        if C_src.shape[1] == m.nu + 1 and m.nu == 29:
            C_src = np.delete(C_src, 22, axis=1)
    else:
        Q_src = m.qpos0[None, :].astype(np.float32)
        V_src = np.zeros((1, m.nv), np.float32)
        C_src = np.zeros((1, m.nu), np.float32)

    results = dict(mode=args.mode, nsub=nsub, iters=iters, rec_words=info["rec_words"],
                   warm_words=jax_ffi.warm_words(), sizeof_sim=info["sizeof_sim"], benchmarks={})
    step_fn = jax_ffi.make_step(iterations=iters, substeps=nsub)

    for B in args.worlds:
        idx = np.arange(B) % len(Q_src)
        q0 = jnp.asarray(Q_src[idx])
        v0 = jnp.asarray(V_src[idx])
        u0 = jnp.asarray(C_src[idx])
        w0 = jnp.zeros((B, jax_ffi.warm_words()), jnp.float32)
        fric = jnp.full((B,), 0.5, jnp.float32)
        com = jnp.zeros((B, info["com_words"]), jnp.float32)

        @jax.jit
        def run_fwd(q, v, w, u):
            def body(carry, _):
                q_, v_, w_ = carry
                q1, v1, w1, _ = jax_ffi.forward(q_, v_, w_, u, fric, com, iterations=iters, substeps=nsub)
                return (q1, v1, w1), None
            (qf, vf, wf), _ = jax.lax.scan(body, (q, v, w), None, length=args.horizon)
            return qf, vf, wf

        @jax.jit
        def run_fwd_bwd(q, v, w, u):
            def loss(q_, v_, u_):
                def body(carry, _):
                    qc, vc, wc = carry
                    q1, v1, w1 = step_fn(qc, vc, wc, u_, fric, com)
                    return (q1, v1, w1), jnp.mean(q1 * q1) + jnp.mean(v1 * v1)
                _, ls = jax.lax.scan(body, (q_, v_, w), None, length=args.horizon)
                return jnp.sum(ls)
            return jax.value_and_grad(loss, argnums=(0, 1, 2))(q, v, u)

        # Warmup
        for _ in range(args.warmup):
            jax.block_until_ready(run_fwd(q0, v0, w0, u0))
        t0 = time.perf_counter()
        for _ in range(args.repeats):
            jax.block_until_ready(run_fwd(q0, v0, w0, u0))
        fwd_ms = (time.perf_counter() - t0) / args.repeats / args.horizon * 1e3

        for _ in range(args.warmup):
            jax.block_until_ready(run_fwd_bwd(q0, v0, w0, u0))
        t0 = time.perf_counter()
        for _ in range(args.repeats):
            jax.block_until_ready(run_fwd_bwd(q0, v0, w0, u0))
        fb_ms = (time.perf_counter() - t0) / args.repeats / args.horizon * 1e3

        results["benchmarks"][str(B)] = dict(
            fwd_ms_per_step=fwd_ms,
            fwdbwd_ms_per_step=fb_ms,
            fwd_steps_per_s=B / (fwd_ms * 1e-3),
            fwdbwd_steps_per_s=B / (fb_ms * 1e-3),
        )
        print(f"[{args.mode}] B={B:4d} H={args.horizon}: fwd={fwd_ms:.3f} ms/step ({B/(fwd_ms*1e-3)/1e6:.2f}M/s) | "
              f"fwd+bwd={fb_ms:.3f} ms/step ({B/(fb_ms*1e-3)/1e6:.2f}M/s)", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
