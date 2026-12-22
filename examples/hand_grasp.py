"""A Sharpa hand on a KUKA arm holding a tool: roll out 256 grasps, take the gradient of the tool's final height with
respect to every servo target, and follow it to lift the tool. Needs a CUDA GPU; run from a clone of the repository."""
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from nablaengine import jax_ffi
from nablaengine.envs.convert import to_engine

WORLDS, STEPS = 256, 16
SCENE = Path(__file__).resolve().parents[1] / "parity" / "bench_diffsim"

m = to_engine((SCENE / "p2p_sharpa_iiwa.xml").read_text()).model    # any MJCF: here 36 dofs, 30 servos, one tool
jax_ffi.VARIANTS = (jax_ffi.FWD_VARIANT, (1, 0))                    # also build the exact gradient (see step below)
info = jax_ffi.init(model=m, foot_pairs=[])                         # compiles the scene's kernels on first use

grasps = np.load(SCENE / "states.npz")                              # 128 grasps, fingers closed on the tool
pick = np.arange(WORLDS) % len(grasps["qpos"])
qpos, qvel, ctrl = (jnp.asarray(grasps[k][pick], jnp.float32) for k in ("qpos", "qvel", "ctrl"))
warm = jnp.zeros((WORLDS, jax_ffi.warm_words()), jnp.float32)
friction, com = jnp.ones(WORLDS), jnp.zeros((WORLDS, info["com_words"]))
tool_z = m.joint("obj").qposadr[0] + 2
low, high = jnp.asarray(m.actuator_ctrlrange.T, jnp.float32)


def rollout(targets):
    """The tool's height in every world after STEPS physics steps; targets is (STEPS, WORLDS, servos)."""
    def step(state, u):    # clamp_kv=1, normal=0: the exact derivative, also for servos at their force limit
        return jax_ffi.step(*state, u, friction, com, substeps=1, clamp_kv=1, normal=0)[:3], None
    return jax.lax.scan(step, (qpos, qvel, warm), targets)[0][0][:, tool_z]


value_and_grad = jax.jit(jax.value_and_grad(lambda targets: rollout(targets).sum()))
targets = jnp.tile(ctrl, (STEPS, 1, 1))
start = rollout(targets)
for i in range(20):
    total, g = value_and_grad(targets)
    print(f"update {i:2d}   mean tool height {float(total) / WORLDS:.4f} m   |gradient| {float(jnp.linalg.norm(g)):.3g}")
    g = g / (jnp.linalg.norm(g, axis=(0, 2), keepdims=True) + 1e-9)    # one unit step per world
    targets = jnp.clip(targets + 0.05 * g, low, high)

gain = 1000 * (rollout(targets) - start)
print(f"the tool ends {float(jnp.median(gain)):.1f} mm higher (median of {WORLDS} grasps); "
      f"higher in {100 * float((gain > 0).mean()):.0f}% of them")
