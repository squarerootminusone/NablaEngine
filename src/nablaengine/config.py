"""The engine's environment knobs, read in one place.

Every DK_* environment variable the engine reads is in KNOBS and documented in docs/configuration.md (CI checks both:
scripts/codegen/check_knobs.py). The engine reads the environment only through `env`, a read-only view of os.environ that
returns exactly what os.environ would, so call sites keep their own parsing and defaults. A build fixes one snapshot of
the DK_* variables for its whole duration (`frozen`), and jax_ffi.init / torch_ffi.build record that snapshot in their
info (`config`), so a run's directory can log the knobs it was built with.
"""

import contextlib
import contextvars
import os
from collections.abc import Mapping

KNOBS = frozenset((
    "DK_ADJ_GEOM_POOL",
    "DK_ADJ_STAGE",
    "DK_ALLOW_UNSUPPORTED",
    "DK_ANCHOR",
    "DK_ANCHOR_SPIN",
    "DK_ARCH",
    "DK_ASSETS_DIR",
    "DK_ASSETS_OFFLINE",
    "DK_ASSETS_REPO",
    "DK_ASSETS_REVISION",
    "DK_BENCH_DATA",
    "DK_BUILD_JOBS",
    "DK_CACHE_DIR",
    "DK_CCD_NT",
    "DK_DEFER_BOX",
    "DK_DIGESTS",
    "DK_ENVS_CUDA_FK",
    "DK_ENVS_FK_CLOSED",
    "DK_ENVS_REUSE_FRAMES",
    "DK_FFI_CMDBUF",
    "DK_FIXTURES",
    "DK_FOREST_CHOL_BLK",
    "DK_FOREST_CONTACT_COOP",
    "DK_FOREST_POST_CAP",
    "DK_FP32_DEFINES",
    "DK_FP64",
    "DK_FP64_DEFINES",
    "DK_HSCALE",
    "DK_KEEP_WORK",
    "DK_MAXCON",
    "DK_NV128_DCHOL_W",
    "DK_NV128_HCHOL",
    "DK_NV128_POST_WPSM",
    "DK_NV128_PRE_WPSM",
    "DK_NVCC_EXTRA",
    "DK_OVERFLOW_WARN",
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
    "DK_SURF_FILE",
    "DK_TAPE_IN",
    "DK_TEST_FORWARD_VIRTUAL_ARCH",
    "DK_TEST_VIRTUAL_ARCH",
))

# The knobs that change how fast a library is and leave the physics alone (at most the order of contacts and the last
# digits: docs/configuration.md), with the values worth trying on a new scene. What a task may set for itself
# (envs.Task.knobs) and what scripts/profile/tune.py tries. Which one helps where: docs/speed.md.
SPEED = {
    "DK_DEFER_BOX": ("0", "1"),
    "DK_CCD_NT": ("2", "4", "6"),
    "DK_RF_DIV_OOL": ("0", "1"),
    "DK_FOREST_CHOL_BLK": ("0", "1"),
    "DK_NV128_DCHOL_W": ("8", "12", "16"),
    "DK_NV128_HCHOL": ("dense",),
    "DK_ADJ_GEOM_POOL": (),  # (on by default; off only saves memory)
}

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

# knobs that were removed (docs/configuration.md "Removed"): name -> the values that select the code that was kept.
# A run that sets one to anything else would silently get other numerics or speed; frozen() refuses it.
REMOVED = {
    "DK_FOREST_LATENCY": ("0",), "DK_FOREST_FUSED": ("0",), "DK_CLAMP_IMPLICIT": ("0",), "DK_CLAMP_IMPLICIT_DELTA": (),
    "DK_FOREST_REUSE_SMALL": ("0",), "DK_FOREST_TREE_CHOL": ("0",), "DK_FOREST_BAM_C2": ("0",),
    "DK_NV128_HFORCE": (), "DK_NV128_HWCOLS": (), "DK_NV128_MCHOL": ("loop",), "DK_NV128_DCHOL": ("blk",),
    "DK_GJK_MJ4": ("0",), "DK_CCD_FLOAT": ("0",), "DK_CCD_DOUBLE_TOL": ("1",), "DK_FOREST_HESS_UNROLL": (),
    "DK_FOREST_CHOL_REG": ("0",), "DK_MIDPHASE": ("auto", "0"), "DK_NV128_REUSE": ("0",),
    "DK_FOREST_CHOL_WIDE": ("1",), "DK_FOREST_CCD_COOP": ("1",), "DK_FOREST_FREE_GYRO": ("1",),
    "DK_CCD_DOUBLE": ("1",), "DK_SORT_CONTACTS": ("1",), "DK_CONTACT_ROLL": ("3",),
    "DK_CY_POOL": ("1",), "DK_DEFER_CYL": ("1",), "DK_IW_HOIST": ("1",), "DK_ENGINE": ("auto", "forest"),
}


def removed_set(snap):
    """{name: value} of the removed knobs in snap set to a value whose code is gone."""
    return {k: v for k, v in snap.items() if k in REMOVED and v.strip() not in ("",) + REMOVED[k]}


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
    bad = removed_set(snap)
    if bad:
        raise ValueError(f"removed knobs set: {bad} (docs/configuration.md, 'Removed'): unset them")
    token = _FROZEN.set(snap)
    try:
        yield dict(snap)
    finally:
        _FROZEN.reset(token)


@contextlib.contextmanager
def task_knobs(values):
    """Within the block, knobs the environment leaves unset have a task's own values ({name: value}, names of SPEED)."""
    bad = sorted(set(values) - set(SPEED))
    if bad:
        raise ValueError(f"not speed settings: {bad} (nablaengine.config.SPEED, docs/speed.md); set physics through init()")
    with frozen({**{k: str(v) for k, v in values.items()}, **snapshot()}) as snap:
        yield snap


def unknown(names):
    """The DK_* names of names that are not knobs (a misspelt variable in a run script, say)."""
    return sorted(n for n in names if n.startswith("DK_") and n not in KNOBS)
