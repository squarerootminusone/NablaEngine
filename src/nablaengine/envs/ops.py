"""The array operations the task definitions use (nablaengine.envs), in JAX: every operation takes and returns float32
arrays, constants come from NumPy via const() (jit embeds them in the compiled computation), and gathers take
index(list)."""
import numpy as np


class JaxOps:
    name = "jax"

    def __init__(self):
        import jax
        import jax.numpy as jnp
        self.jax, self.np = jax, jnp
        for f in ("cos", "sin", "sqrt", "exp", "abs", "tanh", "cosh", "log1p", "maximum", "minimum", "where",
                  "stack", "zeros_like", "ones_like", "arctan2", "einsum", "square", "logical_and", "logical_or"):
            setattr(self, f, getattr(jnp, f))

    def const(self, x, dtype=np.float32):
        return self.np.asarray(np.asarray(x, dtype))

    def index(self, idx):
        """An index array for gathering along an axis (x[:, ops.index(list)])."""
        return np.asarray(idx, np.int32)

    def concat(self, xs, axis=-1):
        return self.np.concatenate(xs, axis=axis)

    def sum(self, x, axis=-1):
        return self.np.sum(x, axis=axis)

    def mean(self, x, axis=-1):
        return self.np.mean(x, axis=axis)

    def prod(self, x, axis=-1):
        return self.np.prod(x, axis=axis)

    def min(self, x, axis=-1):
        return self.np.min(x, axis=axis)

    def max(self, x, axis=-1):
        return self.np.max(x, axis=axis)

    def norm(self, x, axis=-1):
        return self.np.sqrt(self.np.sum(x * x, axis=axis))

    def clip(self, x, lo, hi):
        return self.np.clip(x, lo, hi)

    def cross(self, a, b):
        return self.np.cross(a, b)

    def full(self, shape, v, like=None):
        return self.np.full(shape, v, self.np.float32)

    def zeros(self, shape, like=None, dtype=np.float32):
        return self.np.zeros(shape, dtype)

    def at_set(self, x, idx, v):
        return x.at[idx].set(v)
