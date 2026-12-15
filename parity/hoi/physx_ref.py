"""PhysX reference for hoi.softness: the scene that hoi.physx_export wrote, run in Isaac Lab's PhysX (GPU, TGS).

  /isaac-sim/python.sh physx_ref.py SCENE.json OUT.json [--restitution 0] [--pos-iters 8] [--vel-iters 1] [--substeps 1]

Same start states, timestep, masses and friction as the MuJoCo scene; every world sits 30 m from the next. Measured
from body poses against the floor plane (z of the plane static), so the numbers compare with hoi.softness's floor
contacts: sinking (lowest point below the plane, mm: all steps, and objects at rest), bounce (coefficient of
restitution at impacts faster than 0.3 m/s, largest upward speed within 50 ms over the approach speed), rest drift
(how far objects that are at rest at the start of the last second move during it, mm).
"""
import argparse
import json
import math

p = argparse.ArgumentParser()
p.add_argument("scene")
p.add_argument("out")
p.add_argument("--restitution", type=float, default=0.0)
p.add_argument("--pos-iters", type=int, default=8)
p.add_argument("--vel-iters", type=int, default=1)
p.add_argument("--substeps", type=int, default=1, help="PhysX steps per MuJoCo timestep")
a = p.parse_args()

from isaaclab.app import AppLauncher  # noqa: E402
app = AppLauncher(headless=True).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as su  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402

S = json.loads(open(a.scene).read())
dt = S["timestep"] / a.substeps
sim = su.SimulationContext(su.SimulationCfg(dt=dt, device="cuda:0", gravity=tuple(S["gravity"]),
                                            physx=su.PhysxCfg(solver_type=1)))
plane = [s for s in S["statics"] if s["kind"] == "plane"]
z0 = plane[0]["pos"][2] if plane else 0.0
mu = max(b["friction"] for b in S["bodies"])
mat = su.RigidBodyMaterialCfg(static_friction=mu, dynamic_friction=mu, restitution=a.restitution,
                              restitution_combine_mode="max", friction_combine_mode="max")
su.GroundPlaneCfg(physics_material=mat).func("/World/ground", su.GroundPlaneCfg(physics_material=mat), translation=(0, 0, z0))
W = len(S["starts"])
OFF = 30.0


def mat2quat(R):
    R = np.asarray(R).reshape(3, 3)
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return (w, x, y, z)


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2]


def shape(kind, size, rigid):
    kw = dict(collision_props=su.CollisionPropertiesCfg(), physics_material=mat)
    if rigid is not None:
        kw.update(rigid_props=su.RigidBodyPropertiesCfg(solver_position_iteration_count=a.pos_iters,
                                                        solver_velocity_iteration_count=a.vel_iters,
                                                        max_depenetration_velocity=10.0),
                  mass_props=su.MassPropertiesCfg(mass=rigid))
    if kind == "box":
        return su.CuboidCfg(size=tuple(2 * x for x in size[:3]), **kw)
    if kind == "sphere":
        return su.SphereCfg(radius=size[0], **kw)
    if kind == "capsule":
        return su.CapsuleCfg(radius=size[0], height=2 * size[1], axis="Z", **kw)
    if kind == "cylinder":
        return su.CylinderCfg(radius=size[0], height=2 * size[1], axis="Z", **kw)
    raise ValueError(kind)


for w in range(W):
    for i, s in enumerate(x for x in S["statics"] if x["kind"] != "plane"):
        c = shape(s["kind"], s["size"], None)
        c.func(f"/World/w{w}/static{i}", c, translation=(s["pos"][0] + OFF * w, s["pos"][1], s["pos"][2]),
               orientation=mat2quat(s["mat"]))
objs = []
for i, b in enumerate(S["bodies"]):
    assert max(abs(x) for x in b["gpos"]) < 1e-9, "geom offset from its body: not handled (a rotation is)"
    sp = shape(b["kind"], b["size"], b["mass"])
    for w in range(W):
        sp.func(f"/World/w{w}/obj{i}", sp, translation=(OFF * w, 0, 1 + i), orientation=(1, 0, 0, 0))
    objs.append(RigidObject(RigidObjectCfg(prim_path=f"/World/w.*/obj{i}", spawn=None)))
sim.reset()

dev = "cuda:0"
for i, o in enumerate(objs):
    st = torch.zeros((W, 13), device=dev)
    for w in range(W):
        pos = S["starts"][w]["pos"][i]
        st[w, :3] = torch.tensor([pos[0] + OFF * w, pos[1], pos[2]])
        st[w, 3:7] = torch.tensor(qmul(S["starts"][w]["quat"][i], S["bodies"][i]["gquat"]))   # the geom's frame
        v = S["starts"][w]["vel"][i]   # MuJoCo free joint: linear (world), angular (body frame)
        st[w, 7:10] = torch.tensor(v[:3])
        q = np.array(S["starts"][w]["quat"][i])
        R = np.array([[1 - 2 * (q[2]**2 + q[3]**2), 2 * (q[1]*q[2] - q[0]*q[3]), 2 * (q[1]*q[3] + q[0]*q[2])],
                      [2 * (q[1]*q[2] + q[0]*q[3]), 1 - 2 * (q[1]**2 + q[3]**2), 2 * (q[2]*q[3] - q[0]*q[1])],
                      [2 * (q[1]*q[3] - q[0]*q[2]), 2 * (q[2]*q[3] + q[0]*q[1]), 1 - 2 * (q[1]**2 + q[2]**2)]])
        st[w, 10:13] = torch.tensor(R @ np.array(v[3:]))
    o.write_root_state_to_sim(st)


def lowest(kind, size, pos, quat):
    """Lowest z of the shape (W,) given positions (W,3) and quaternions (W,4 wxyz), torch."""
    w, x, y, z = quat.unbind(-1)
    R = torch.stack([torch.stack([1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)], -1),
                     torch.stack([2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)], -1),
                     torch.stack([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)], -1)], -2)
    if kind == "sphere":
        return pos[:, 2] - size[0]
    if kind == "box":
        c = torch.tensor([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], device=pos.device, dtype=pos.dtype) * torch.tensor(size[:3], device=pos.device, dtype=pos.dtype)
        return (pos[:, None, 2] + (R[:, None, 2, :] * c[None]).sum(-1)).min(-1).values
    if kind == "capsule":
        ez = R[:, 2, 2]
        return pos[:, 2] - size[1] * ez.abs() - size[0]
    if kind == "cylinder":
        ez = R[:, 2, 2]
        return pos[:, 2] - size[1] * ez.abs() - size[0] * torch.sqrt((1 - ez * ez).clamp(min=0))
    raise ValueError(kind)


n_steps = int(round(S["seconds"] / S["timestep"]))
sink_all, sink_rest, bounce = [], [], []
pending = {}
last_sec = int(round(1.0 / S["timestep"]))
rest0 = None
for t in range(n_steps):
    for _ in range(a.substeps):
        sim.step(render=False)
    for o in objs:
        o.update(dt * a.substeps)
    for i, (o, b) in enumerate(zip(objs, S["bodies"])):
        pos = o.data.root_pos_w.clone(); pos[:, 0] -= OFF * torch.arange(W, device=dev)
        low = lowest(b["kind"], b["size"], pos, o.data.root_quat_w) - z0
        vel = o.data.root_lin_vel_w
        pen = (-low).clamp(min=0)
        touching = low < 1e-3
        sink_all += pen[touching].tolist()
        slow = vel.norm(dim=-1) < 0.01
        sink_rest += pen[touching & slow].tolist()
        for w in range(W):
            k = (i, w)
            if k in pending:
                ap, left, mx = pending[k]
                mx = max(mx, float(vel[w, 2]))
                if left <= 1:
                    bounce.append(mx / ap); del pending[k]
                else:
                    pending[k] = (ap, left - 1, mx)
            elif bool(touching[w]) and float(vel[w, 2]) < -0.3:
                pending[k] = (-float(vel[w, 2]), int(round(0.05 / S["timestep"])), 0.0)
    if t == n_steps - last_sec:
        rest0 = [(o.data.root_pos_w.clone(), o.data.root_lin_vel_w.norm(dim=-1) < 0.01) for o in objs]
drift = []
if rest0 is not None:
    for (p0, slow), o in zip(rest0, objs):
        d = (o.data.root_pos_w - p0).norm(dim=-1)
        drift += d[slow].tolist()


def stats(x, scale=1.0):
    x = np.asarray(x, float) * scale
    return None if not len(x) else dict(n=int(len(x)), median=float(np.median(x)), p99=float(np.percentile(x, 99)), max=float(x.max()))


r = dict(scene=S["scene"], engine="physx", restitution=a.restitution, pos_iters=a.pos_iters, vel_iters=a.vel_iters,
         substeps=a.substeps, timestep=dt, worlds=W, sink_static_mm=stats(sink_all, 1e3), sink_rest_mm=stats(sink_rest, 1e3),
         bounce_e=stats(bounce), rest_drift_mm=stats(drift, 1e3))
open(a.out, "w").write(json.dumps(r))
f = lambda s: "-" if not s else f"{s['median']:.3g}/{s['p99']:.3g}/{s['max']:.3g}"
print(f"PHYSX {S['scene']} e={a.restitution} it={a.pos_iters}/{a.vel_iters} x{a.substeps}: sink at rest {f(r['sink_rest_mm'])} mm, "
      f"all {f(r['sink_static_mm'])} mm | bounce {f(r['bounce_e'])} | rest drift {f(r['rest_drift_mm'])} mm/1s", flush=True)
import os  # noqa: E402
os._exit(0)   # (app.close() hangs in this container)
