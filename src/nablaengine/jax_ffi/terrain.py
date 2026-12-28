"""A terrain build's ground: the upload (set_terrain) and rays against it (raycast, grid_pattern)."""
import ctypes

import mujoco
import numpy as np

from nablaengine.codegen import ffi_common as _ffi_common
from nablaengine.codegen.compiler import real_dtype

from .library import _STATE, init

_TERRAIN = {}


def set_terrain(terrain, devices=None, cell=1.0):
    """Upload a nablaengine.contact.terrain.Terrain for a terrain build (init(terrain=...)) to the given JAX GPU devices
    (default all); replaces the previous one. cell: the broad-phase grid's cell size in metres."""
    import jax
    import jax.numpy as jnp
    init()
    if not _STATE["info"].get("terrain"):
        raise RuntimeError("nablaengine.jax_ffi: set_terrain needs a terrain build: init(terrain=TerrainConfig(...))")
    if len(terrain.boxes):
        from nablaengine.contact import terrain as T
        m_cur = _STATE["m"]
        tg_cur = T.robot_terrain_geoms(m_cur, _STATE["info"]["foot_pairs"], _STATE["info"]["terrain"]["geoms"])
        box_ok = {int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_BOX)}
        bad = [m_cur.geom(g).name or str(g) for g, _, _ in tg_cur if int(m_cur.geom_type[g]) not in box_ok]
        if bad:
            raise ValueError(f"nablaengine.jax_ffi: static terrain boxes do not support mesh/cylinder/ellipsoid robot "
                             f"geoms ({bad}); use heightfields or restrict TerrainConfig.geoms")
    packed = terrain.pack(cell)
    if real_dtype() == np.float64:
        # (NablaMimic) the double build: the terrain's own float64 boxes, heightfield headers (pose, rotation, size) and
        # heights, not pack's float32 roundings of them (a header rounded to float32 moves the surface by ~1e-9 m,
        # a 1e-6 change of a contact force against MuJoCo C)
        packed["boxes"] = np.asarray(terrain.boxes, np.float64).reshape(packed["boxes"].shape)
        packed["hf_head"] = np.asarray(terrain.hf_head, np.float64).reshape(packed["hf_head"].shape)
        packed["hf_data"] = np.asarray(terrain.hf_data, np.float64).reshape(-1)
    _terrain_material_check(packed)
    packed["material"] = terrain.material_upload(_STATE["info"].get("terrain"))
    _STATE["terrain_sand"] = packed["sand"]
    order = _ffi_common.TERRAIN_ORDER
    jax.effects_barrier()  # ensure in-flight kernels finish reading the previous terrain before overwriting g_ter
    for d in devices or [d for d in jax.local_devices() if d.platform == "gpu"]:
        arrs = []
        for k in order:
            x = np.ascontiguousarray(packed[k]).reshape(-1)
            if x.size == 0:
                x = np.zeros(1, x.dtype)
            if x.dtype == np.float32 and real_dtype() == np.float64:
                # (NablaMimic) the double build (DK_FP64=1) reads every device float as a double: the terrain's
                # float32 words go up as float64, else its heights are garbage and no terrain contact is found
                x = x.astype(np.float64)
            arrs.append(jax.device_put(jnp.asarray(x), d))
        for x in arrs:
            x.block_until_ready()
        ptrs = (ctypes.c_void_p * 9)(*[x.unsafe_buffer_pointer() for x in arrs])
        for u in _STATE["info"]["terrain_units"]:
            rc = getattr(_STATE["lib"], f"{u}_set_terrain")(int(d.local_hardware_id), ctypes.cast(ptrs, ctypes.c_void_p))
            if rc:
                raise RuntimeError(f"nablaengine.jax_ffi: the terrain upload failed ({rc})")
        for f in _STATE.get("terrain_hooks", ()):
            rc = f(int(d.local_hardware_id), ctypes.cast(ptrs, ctypes.c_void_p))
            if rc:
                raise RuntimeError(f"nablaengine.jax_ffi: the terrain upload failed ({rc})")
        _TERRAIN[d.id] = arrs


def _terrain_material_check(packed, info=None):
    _ffi_common.terrain_material_check(packed, info if info is not None else _STATE["info"])


def _yaw_rotation(rot):
    import jax.numpy as jnp
    x = rot[:, :, 0].at[:, 2].set(0.0)
    xn = jnp.linalg.norm(x, axis=1)
    y = rot[:, :, 1].at[:, 2].set(0.0)
    y = y / jnp.maximum(jnp.linalg.norm(y, axis=1), 1e-6)[:, None]
    sing = xn < 0.1
    xy = jnp.stack([y[:, 1], -y[:, 0], jnp.zeros_like(y[:, 0])], 1)
    x = jnp.where(sing[:, None], xy, x)
    xn = jnp.where(sing, 1.0, xn)
    x = x / jnp.maximum(xn, 1e-6)[:, None]
    z = jnp.zeros_like(x[:, 0])
    return jnp.stack([jnp.stack([x[:, 0], -x[:, 1], z], 1), jnp.stack([x[:, 1], x[:, 0], z], 1),
                      jnp.stack([z, z, jnp.ones_like(z)], 1)], 1)


def grid_pattern(size=(1.0, 1.0), resolution=0.1, direction=(0.0, 0.0, -1.0)):
    """(offsets (N, 3), directions (N, 3)) as mjlab's GridPatternCfg (NumPy float32; torch_ffi.grid_pattern)."""
    x = np.arange(-size[0] / 2, size[0] / 2 + resolution * 0.5, resolution, dtype=np.float32)
    y = np.arange(-size[1] / 2, size[1] / 2 + resolution * 0.5, resolution, dtype=np.float32)
    gx, gy = np.meshgrid(x, y, indexing="xy")
    off = np.zeros((gx.size, 3), np.float32)
    off[:, 0], off[:, 1] = gx.ravel(), gy.ravel()
    d = np.asarray(direction, np.float32)
    return off, np.broadcast_to(d / np.linalg.norm(d), off.shape).copy()


def raycast(pos, rot, offsets, directions, alignment="base", max_distance=10.0):
    """Height scan / depth rays against the terrain, as torch_ffi.raycast (mjlab's RayCastSensor): pos (B, 3), rot
    (B, 3, 3), offsets / directions (N, 3); returns dict(distances (B, N), normals_w (B, N, 3), hit_pos_w (B, N, 3)).
    Traceable (jax.jit); not differentiable."""
    import jax
    import jax.numpy as jnp
    init()
    if "rays" not in _STATE["targets"]:
        raise RuntimeError("nablaengine.jax_ffi: raycast needs a terrain build: init(terrain=TerrainConfig(...))")
    dt = real_dtype()
    jdt = jnp.dtype(dt)
    pos, rot = jnp.asarray(pos, jdt), jnp.asarray(rot, jdt)
    offsets, directions = jnp.asarray(offsets, jdt), jnp.asarray(directions, jdt)
    R = _ffi_common.raycast_rotation(
        rot, alignment, _yaw_rotation,
        lambda r: jnp.broadcast_to(jnp.eye(3, dtype=jdt), r.shape))
    origins = pos[:, None] + jnp.einsum("bij,nj->bni", R, offsets)
    rays = jnp.einsum("bij,nj->bni", R, directions)
    B, N = origins.shape[:2]
    dist, nrm = jax.ffi.ffi_call(_STATE["targets"]["rays"],
                                 (jax.ShapeDtypeStruct((B, N), jdt), jax.ShapeDtypeStruct((B, N, 3), jdt)))(
        origins, rays, max_distance=dt(max_distance))
    dist, nrm = jax.lax.stop_gradient(dist), jax.lax.stop_gradient(nrm)
    hit = dist >= 0
    hit_pos = jnp.where(hit[..., None], origins + rays * jnp.maximum(dist, 0.0)[..., None], origins)
    return dict(distances=dist, normals_w=nrm, hit_pos_w=hit_pos)
