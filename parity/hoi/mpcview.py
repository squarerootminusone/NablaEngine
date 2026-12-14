"""Look at mpc5's result: for the two best-held and the worst window of a scene, float64 MuJoCo C replays of the
retargeted targets (plain) and of the MPC targets, rendered at GRAB's lift onset, GRAB's highest frame (two azimuths)
and the window's end, with GRAB's object position as a green marker (the simulated object should sit on it). One PNG
per window.

  MUJOCO_GL=osmesa python -m hoi.mpcview --scene s5_grab_phone --tag _mj256 --mpc ../out/mpc5 --out ../out/mpcview
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import mjc, scenes
from .grablift import LIFT, grab_windows


def render(r, m, d, q, lookat, az, el, dist, marker):
    d.qpos[:] = q
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, dist, az, el
    r.update_scene(d, cam)
    s = r.scene
    if s.ngeom < s.maxgeom:
        mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.012, 0, 0]),
                            np.asarray(marker, np.float64), np.eye(3).ravel(), np.array([0.1, 0.8, 0.2, 0.65], np.float32))
        s.ngeom += 1
    return Image.fromarray(r.render())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--tag", default="_mj256")
    ap.add_argument("--mpc", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
    W = grab_windows(sc)
    res = json.loads((Path(a.mpc) / f"{a.scene}{a.tag}.mpc.json").read_text())
    C = np.load(Path(a.mpc) / f"{a.scene}{a.tag}.mpc_ctrl.npy")
    wins = res["wins"]
    trk = np.array([r["track"] for r in res["tracked"]])
    order = np.argsort(trk)
    pick = [int(order[0]), int(order[1]), int(order[-1])]
    U = sc.ctrl[:, wins].astype(np.float64)
    oa = m.jnt_qposadr[m.joint("obj").id]
    T = C.shape[0]
    font = ImageFont.load_default()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = mujoco.Renderer(m, 300, 400)
    d = mujoco.MjData(m)
    for i in pick:
        b = wins[i]
        sel = [i]
        rp = mjc.rollout(m, sc.qpos0[[b]], sc.qvel0[[b]], U[:, sel], sc.substeps)["qpos"][:, 0]
        rm = mjc.rollout(m, sc.qpos0[[b]], sc.qvel0[[b]], C[:, sel], sc.substeps)["qpos"][:, 0]
        g = W["obj_pos"][b]
        z = g[:, 2] - g[0, 2]
        k_on = int(np.argmax(z > 0.01))
        k_pk = int(np.argmax(z))
        moments = [("lift onset", k_on, 135), ("GRAB highest", k_pk, 135), ("GRAB highest", k_pk, 45), ("end", T, 135)]
        rows = []
        for lab, q in (("plain replay", rp), ("sampling MPC", rm)):
            panels = []
            for name, k, az in moments:
                img = render(r, m, d, q[k], g[k], az, -20, 0.55, g[k])
                dd = ImageDraw.Draw(img)
                err = np.linalg.norm(q[k, oa:oa + 3] - g[k]) * 100
                txt = f"{lab} | {name} t={k * 0.02:.2f}s az {az} | object {err:.1f} cm from GRAB's"
                dd.rectangle([0, 0, 8 + int(dd.textlength(txt, font=font)), 14], fill=(255, 255, 255))
                dd.text((4, 2), txt, fill=(20, 20, 30), font=font)
                panels.append(img)
            row = Image.new("RGB", (sum(p.width for p in panels), panels[0].height), "white")
            x = 0
            for p in panels:
                row.paste(p, (x, 0))
                x += p.width
            rows.append(row)
        img = Image.new("RGB", (rows[0].width, sum(rr.height for rr in rows)), "white")
        y = 0
        for rr in rows:
            img.paste(rr, (0, y))
            y += rr.height
        f = out / f"{a.scene}_w{b:02d}.png"
        img.save(f)
        print(f"{f}  window {b}: MPC median distance {trk[i] * 100:.1f} cm, GRAB rise {z.max() * 100:.0f} cm", flush=True)
    r.close()


if __name__ == "__main__":
    main()
