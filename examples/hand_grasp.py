"""A Sharpa hand on a KUKA arm closed on a tool: roll out 256 grasps, take the gradient of the tool's final spin with
respect to every servo target of every step, and check it against finite differences of the same rollout. Needs a CUDA
GPU; run from a clone of the repository."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from nablaengine import jax_ffi
from nablaengine.envs.convert import to_engine

WORLDS, STEPS, EPS = 256, 16, 1e-4
SCENE = Path(__file__).resolve().parents[1] / "parity" / "bench_diffsim"

m = to_engine((SCENE / "p2p_sharpa_iiwa.xml").read_text()).model    # any MJCF: here 36 dofs, 30 servos, one tool
jax_ffi.VARIANTS = (jax_ffi.FWD_VARIANT, (1, 0))                    # also build the exact gradient (see step below)
info = jax_ffi.init(model=m, foot_pairs=[])                         # compiles the scene's kernels on first use

grasps = np.load(SCENE / "states.npz")                              # 128 grasps, fingers closed on the tool
pick = np.arange(WORLDS) % len(grasps["qpos"])
qpos, qvel, ctrl = (jnp.asarray(grasps[k][pick], jnp.float32) for k in ("qpos", "qvel", "ctrl"))
warm = jnp.zeros((WORLDS, jax_ffi.warm_words()), jnp.float32)
friction, com = jnp.ones(WORLDS), jnp.zeros((WORLDS, info["com_words"]))
spin = m.joint("obj").dofadr[0] + 5                                 # the tool's angular velocity about its own z axis


def rollout(targets):
    """The tool's spin (rad/s) in every world after STEPS physics steps; targets is (STEPS, WORLDS, servos)."""
    def step(state, u):    # clamp_kv=1, normal=0: the exact derivative, also for servos at their force limit
        return jax_ffi.step(*state, u, friction, com, substeps=1, clamp_kv=1, normal=0)[:3], None
    return jax.lax.scan(step, (qpos, qvel, warm), targets)[0][1][:, spin]


targets = jnp.tile(ctrl, (STEPS, 1, 1))
grad = jax.jit(jax.grad(lambda t: rollout(t).sum()))(targets)       # (STEPS, WORLDS, servos), through every contact

# In each world, move all targets by EPS along the gradient: the spin must change by EPS times the gradient's length.
length = jnp.linalg.norm(grad, axis=(0, 2))
move = EPS * grad / (length[None, :, None] + 1e-30)
slope = (rollout(targets + move) - rollout(targets - move)) / (2 * EPS)
error = (jnp.abs(slope - length) / length)[length > 0]              # a few tools do not respond to the hand at all
print(f"{WORLDS} grasps, {STEPS} steps: gradient {grad.shape}, finite: {bool(jnp.isfinite(grad).all())}")
print(f"against finite differences: median error {100 * float(jnp.median(error)):.1f}%, "
      f"under 5% in {100 * float((error < 0.05).mean()):.0f}% of the grasps (they break down where a contact switches)")
