"""The engine's environment knobs, read in one place.

Every DK_* environment variable the engine reads is in KNOBS and documented in docs/configuration.md (CI checks both:
scripts/check_knobs.py). The engine reads the environment only through `env`, a read-only view of os.environ that
returns exactly what os.environ would, so call sites keep their own parsing and defaults. A build fixes one snapshot of
the DK_* variables for its whole duration (`frozen`), and jax_ffi.init / torch_ffi.build record that snapshot in their
info (`config`), so a run's directory can log the knobs it was built with.
"""

import contextlib
import contextvars
import os
from collections.abc import Mapping

KNOBS = frozenset((
    "DK_ADJ2W",
    "DK_ADJ_STAGE",
    "DK_ALLOW_UNSUPPORTED",
    "DK_ANCHOR",
    "DK_ANCHOR_SPIN",
    "DK_ARCH",
    "DK_BACKEND",
    "DK_BENCH_DATA",
    "DK_BUILD_JOBS",
    "DK_CACHE_DIR",
    "DK_CCD_DOUBLE",
    "DK_CCD_DOUBLE_TOL",
    "DK_CCD_FLOAT",
    "DK_CCD_NT",
    "DK_CLAMP_IMPLICIT",
    "DK_CLAMP_IMPLICIT_DELTA",
    "DK_CONTACT_ROLL",
    "DK_CY_POOL",
    "DK_DEFER_BOX",
    "DK_DEFER_CYL",
    "DK_DEFINES",
    "DK_DIGESTS",
    "DK_ENGINE",
    "DK_ENVS_FK",
    "DK_ENVS_REUSE_FRAMES",
    "DK_FFI_CMDBUF",
    "DK_FIXTURES",
    "DK_FOREST_BAM_C2",
    "DK_FOREST_CCD_COOP",
    "DK_FOREST_CHOL_BLK",
    "DK_FOREST_CHOL_REG",
    "DK_FOREST_CHOL_WIDE",
    "DK_FOREST_CONTACT_COOP",
    "DK_FOREST_FREE_GYRO",
    "DK_FOREST_FUSED",
    "DK_FOREST_HESS_UNROLL",
    "DK_FOREST_LATENCY",
    "DK_FOREST_POST_CAP",
    "DK_FOREST_REUSE_SMALL",
    "DK_FOREST_TREE_CHOL",
    "DK_FP32_DEFINES",
    "DK_FP64",
    "DK_FP64_DEFINES",
    "DK_GJK_MJ4",
    "DK_HSCALE",
    "DK_IW_HOIST",
    "DK_KEEP_WORK",
    "DK_MAXCON",
    "DK_METAL_ADJ_DEVICE",
    "DK_METAL_CACHE",
    "DK_METAL_CCD",
    "DK_METAL_CHOL",
    "DK_METAL_FFI_DEFINES",
    "DK_METAL_FFI_SLOTS",
    "DK_METAL_NEWTON_REUSE",
    "DK_METAL_PREBUILT_HOST",
    "DK_METAL_RUNTIME",
    "DK_METAL_SPLIT_ORDER",
    "DK_METAL_WPT",
    "DK_MIDPHASE",
    "DK_NV128_DCHOL",
    "DK_NV128_DCHOL_W",
    "DK_NV128_HCHOL",
    "DK_NV128_HFORCE",
    "DK_NV128_HWCOLS",
    "DK_NV128_MCHOL",
    "DK_NV128_POST_WPSM",
    "DK_NV128_PRE_WPSM",
    "DK_NV128_REUSE",
    "DK_NVCC_EXTRA",
    "DK_OVERFLOW_WARN",
    "DK_PRE2W",
    "DK_PRE2W_MINB",
    "DK_RAYS_FLAGS",
    "DK_RF_DIV_OOL",
    "DK_SM103_FOREST_ADJ_CAP",
    "DK_SM103_FRONTEND",
    "DK_SM103_REG_CAPS",
    "DK_SM120_FORWARD_FRONTEND",
    "DK_SM120_FRONTEND",
    "DK_SM120_PRE_CAP",
    "DK_SM90_ADJ_CAP",
    "DK_SM90_CAPBOX_COOP",
    "DK_SM90_FOREST_ADJ_CAP",
    "DK_SM90_REG_CAPS",
    "DK_SOFT_JOINT",
    "DK_SORT_CONTACTS",
    "DK_TAPE_IN",
    "DK_TEST_FORWARD_VIRTUAL_ARCH",
    "DK_TEST_VIRTUAL_ARCH",
    "DK_TORCH_ARTIFACT",
    "DK_TREE_CHOL",
    "DK_TREE_CHOL_EMIT",
))

_FROZEN = contextvars.ContextVar("nablaengine_config_frozen", default=None)


class _Env(Mapping):
    """os.environ, read-only; inside `frozen(...)` the DK_* names come from the frozen snapshot."""

    def _snap(self):
        return _FROZEN.get()

    def __getitem__(self, k):
        snap = self._snap()
        if snap is not None and isinstance(k, str) and k.startswith("DK_"):
            return snap[k]
        return os.environ[k]

    def get(self, k, default=None):
        try:
            return self[k]
        except KeyError:
            return default

    def __contains__(self, k):
        try:
            self[k]
        except KeyError:
            return False
        return True

    def __iter__(self):
        snap = self._snap()
        if snap is None:
            return iter(os.environ)
        return iter([k for k in os.environ if not k.startswith("DK_")] + list(snap))

    def __len__(self):
        return sum(1 for _ in self)


env = _Env()


def snapshot():
    """{name: value} of the DK_* variables set now (inside `frozen`, the frozen ones)."""
    snap = _FROZEN.get()
    if snap is not None:
        return dict(snap)
    return {k: v for k, v in os.environ.items() if k.startswith("DK_")}


@contextlib.contextmanager
def frozen(values=None):
    """Within the block, `env` answers DK_* reads from values (default: the snapshot taken on entry), so a build sees
    one configuration from start to end. Nested blocks keep the outer snapshot unless values is given."""
    if values is None and _FROZEN.get() is not None:
        yield dict(_FROZEN.get())
        return
    snap = dict(snapshot() if values is None else values)
    token = _FROZEN.set(snap)
    try:
        yield dict(snap)
    finally:
        _FROZEN.reset(token)


def unknown(names):
    """The DK_* names of names that are not knobs (a misspelt variable in a run script, say)."""
    return sorted(n for n in names if n.startswith("DK_") and n not in KNOBS)
