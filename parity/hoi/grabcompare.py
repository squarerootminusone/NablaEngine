"""GRAB's own hand next to the retargeted Shadow hand, from the GRAB viewer export (dexhand export_web, set grab5).

Per clip, at GRAB's first hand-object contact and at the object's highest point, three panels with the same camera:
  GRAB      the subject's MANO hand and the object as GRAB recorded them
  retarget  the Shadow hand at the retargeted pose (the clip's joint angles and wrist) and GRAB's object
  replay    the Shadow hand and the object in the open-loop MuJoCo replay of the clip (the export's "sim")
Rendered with MuJoCo (MUJOCO_GL=osmesa on a login node works) into one PNG per clip.

  python -m hoi.grabcompare --export <web/grab3d5> --clips s1_phone_pass_1 s1_hammer_pass_1 --out <dir>
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SKIN = (0.93, 0.72, 0.6, 1.0)
OBJ = (0.25, 0.5, 0.85, 1.0)


def load(export, name):
    man = json.loads((export / "manifest.json").read_text())
    pos = np.fromfile(export / "mesh_pos.bin", np.float32)   # flat; a mesh's "v" and "i" offsets count floats / indices
    idx = np.fromfile(export / "mesh_idx.bin", np.uint32)
    c = next(c for c in man["clips"] if c["name"] == name)
    T, NB = c["T"], c["NB"]
    raw = (export / "clips" / f"{name}.bin").read_bytes()
    o = 0

    def take(dt, shape):
        nonlocal o
        n = int(np.prod(shape)) * np.dtype(dt).itemsize
        a = np.frombuffer(raw[o:o + n], dt).reshape(shape)
        o += n
        return a

    kin = take(np.float32, (T, NB, 7))
    sim = take(np.float32, (T, NB, 7))
    joints = take(np.float32, (T, 21, 3))
    verts = take(np.int16, (T, 778, 3)).astype(np.float64) * 1e-4
    flags = take(np.uint8, (T, 12))
    assert o == len(raw), (o, len(raw))
    return man, pos, idx, c, kin, sim, joints, verts, flags


def mesh_of(man, pos, idx, k):
    e = man["meshes"][k]
    return pos[e["v"]:e["v"] + 3 * e["nv"]].reshape(-1, 3), idx[e["i"]:e["i"] + e["ni"]].reshape(-1, 3)


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def rotate(q, v):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, np.float64))
    return m.reshape(3, 3) @ v


def scene(man, pos, idx, c, row, mano_v=None, shadow=True):
    """An MjSpec of static geoms: the table, the object at row[obj] and the Shadow hand from the body poses in row (or
    the MANO mesh mano_v instead)."""
    s = mujoco.MjSpec()
    s.visual.global_.offwidth, s.visual.global_.offheight = 640, 480
    s.visual.headlight.ambient = [0.45, 0.45, 0.45]
    s.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                  rgb1=[1, 1, 1], rgb2=[1, 1, 1], width=8, height=8)
    w = s.worldbody
    tx, ty, tz = man["table"]["half"]
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[tx, ty, tz], pos=[0, 0, -tz], rgba=[0.62, 0.57, 0.52, 1])
    w.add_light(pos=[0.3, -0.3, 1.5], dir=[-0.2, 0.2, -1], diffuse=[0.4, 0.4, 0.4])
    used = {}

    def mesh(k, v=None):
        key = (k, v is not None)
        if key not in used or v is not None:
            vv, ff = mesh_of(man, pos, idx, k)
            nm = f"m{k}_{len(used)}"
            s.add_mesh(name=nm, uservert=(v if v is not None else vv).ravel().tolist(), userface=ff.ravel().tolist())
            used[key] = nm
        return used[key]

    ob = c["NB"] - 1
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh(c["obj"]), pos=row[ob, :3].tolist(),
               quat=row[ob, 3:].tolist(), rgba=list(OBJ))
    if mano_v is not None:
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh(0, mano_v), rgba=list(SKIN))
    elif shadow:
        for g in man["shadow"]["geoms"]:
            b = row[g["body"]]
            p = b[:3] + rotate(b[3:], np.asarray(g["pos"]))
            q = quat_mul(b[3:], g["quat"])
            w.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh(g["mesh"]), pos=p.tolist(), quat=q.tolist(),
                       rgba=g["rgba"])
    return s.compile()


def shot(m, lookat, az, el=-20, dist=0.42, size=(420, 330)):
    r = mujoco.Renderer(m, size[1], size[0])
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, dist, az, el
    r.update_scene(d, cam)
    img = Image.fromarray(r.render())
    r.close()
    return img


def label(img, text, font):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 8 + int(d.textlength(text, font=font)), 20], fill=(255, 255, 255))
    d.text((4, 3), text, fill=(20, 20, 30), font=font)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--az", type=float, nargs="+", default=[135.0, 45.0])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    for name in a.clips:
        man, pos, idx, c, kin, sim, joints, verts, flags = load(a.export, name)
        ob = c["NB"] - 1
        z = kin[:, ob, 2]
        touch = np.nonzero(flags[:, :6].any(1))[0]
        t_c = int(touch[0]) if len(touch) else 0
        t_l = int(np.argmax(z))
        rows = []
        for t, what in ((t_c, "first GRAB contact"), (t_l, "object highest (GRAB)")):
            look = kin[t, ob, :3].astype(np.float64)
            for az in a.az:
                panels = [
                    label(shot(scene(man, pos, idx, c, kin[t], mano_v=verts[t]), look, az), f"GRAB hand  t={t / c['fps']:.2f}s  {what}", font),
                    label(shot(scene(man, pos, idx, c, kin[t]), look, az), "retargeted Shadow, GRAB's object", font),
                    label(shot(scene(man, pos, idx, c, sim[t]), 0.5 * (look + sim[t, ob, :3]), az,
                               dist=0.42 + 1.3 * float(np.linalg.norm(look - sim[t, ob, :3]))),
                          f"open-loop replay (object {100 * (sim[t, ob, 2] - sim[0, ob, 2]):.1f} cm up, GRAB {100 * (z[t] - z[0]):.1f})", font),
                ]
                row = Image.new("RGB", (sum(p.width for p in panels), panels[0].height), "white")
                x = 0
                for p in panels:
                    row.paste(p, (x, 0))
                    x += p.width
                rows.append(row)
        out = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
        y = 0
        for r in rows:
            out.paste(r, (0, y))
            y += r.height
        out.save(a.out / f"{name}.png")
        print(name, c["object"], f"pen {c['pen_mm']:.1f} mm, lift {c['lift_cm']:.0f} cm, picked {c['picked']}", flush=True)


if __name__ == "__main__":
    main()
