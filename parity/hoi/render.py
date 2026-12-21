"""Render a validated scene from four camera angles: MuJoCo's rollout as a translucent shell, NablaEngine's rollout as
a slightly smaller solid green core inside it. Where the two agree the core sits centred in the shell.

  python -m hoi.render --scene s1_push_cube --dir out/stage1 [--worlds 0 worst median] [--video]
  python -m hoi.render --gallery s1_push_cube s1_push_tall ... --dir out/stage1 --name stage1

Writes <scene>_w<world>.jpg (a contact sheet: rows = views, columns = times) and with --video an mp4 of the 2 x 2 view
grid at real time. --gallery writes one sheet with a row per scene (its worst world, three-quarter view). Each frame
is labelled with the distance between the two object positions at that time.
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from . import scenes

VIEWS = (("three-quarter", 135, -25), ("side", 90, -6), ("front", 0, -6), ("top", 90, -89))


def viz_state(mv, m, q_ref, q_eng):
    """qpos of the viz model from the two physics states (joints matched by name; ghosts carry the engine's state)."""
    q = np.array(mv.qpos0)
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        a = int(m.jnt_qposadr[j])
        w = 7 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
        for pre, src in (("", q_ref), ("ghost_", q_eng)):
            jv = mujoco.mj_name2id(mv, mujoco.mjtObj.mjOBJ_JOINT, pre + name)
            if jv >= 0:
                b = int(mv.jnt_qposadr[jv])
                q[b:b + w] = src[a:a + w]
    return q


def camera(lookat, dist, az, el):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


def label(img, text):
    d = ImageDraw.Draw(img)
    font = _font(13)
    d.rectangle([0, 0, 10 + int(d.textlength(text, font=font)), 19], fill=(255, 255, 255))
    d.text((5, 3), text, fill=(20, 20, 30), font=font)
    return img


def frames(sc, ref, eng, w, steps, size=(400, 300), views=VIEWS, err=None):
    m = mujoco.MjModel.from_xml_string(sc.xml)
    mv = mujoco.MjModel.from_xml_string(sc.viz_xml)
    for g in range(mv.ngeom):   # step 10's terrain sits in geom group 3 (for its height rays), which MuJoCo hides
        if (mujoco.mj_id2name(mv, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("terrain"):
            mv.geom_group[g] = 0
    d = mujoco.MjData(mv)
    r = mujoco.Renderer(mv, height=size[1], width=size[0])
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    mv.vis.scale.contactwidth, mv.vis.scale.contactheight = 0.012, 0.004
    adr = [int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    pts = np.concatenate([ref[:, w, a:a + 3] for a in adr] + [eng[:, w, a:a + 3] for a in adr])
    from .validate import body_pose   # (step 18) bodies on hinge or slide joints, by their centres of mass
    jointed = [b for b in sc.obj_bodies if m.jnt_type[m.body_jntadr[m.body(b).id]] != mujoco.mjtJoint.mjJNT_FREE]
    if jointed:
        pts = np.concatenate([pts] + [body_pose(m, b, x[:, w])[0] for b in jointed for x in (ref, eng)])
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "base_x") >= 0:   # a hand: keep its moving bodies in view too
        dm = mujoco.MjData(m)
        hand = [b for b in range(1, m.nbody) if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_HINGE]
        hp = []
        for t in np.linspace(0, ref.shape[0] - 1, 9).round().astype(int):
            dm.qpos[:] = ref[t, w]
            mujoco.mj_kinematics(m, dm)
            hp.append(dm.xpos[hand].copy())
        pts = np.concatenate([pts] + hp)
    lo, hi = pts.min(0), pts.max(0)
    look = 0.5 * (lo + hi)
    look[2] = max(look[2], 0.04)
    big = max(float(m.geom_rbound[g]) for g in range(m.ngeom) if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE)
    big = min(big, 0.12)
    # close framing: the workspace (both rollouts' objects, a hand's moving bodies) fills most of the frame
    dist = 0.06 + 1.0 * float(np.linalg.norm(hi - lo)) + 0.9 * big
    out = []
    for t in steps:
        d.qpos[:] = viz_state(mv, m, ref[t, w], eng[t, w])
        d.qvel[:] = 0
        mujoco.mj_forward(mv, d)
        row = []
        e = "" if err is None else f"  apart {1e3 * err[t, w]:.4f} mm"
        for name, az, el in views:
            r.update_scene(d, camera(look, dist, az, el), opt)
            row.append(label(Image.fromarray(r.render()), f"{name}  t={t * scenes.CONTROL_DT:.2f}s{e}"))
        out.append(row)
    r.close()
    return out


def frames_close(sc, ref, eng, w, steps, size=(400, 300), err=None, near=0.45, close=0.18):
    """(--close) Cameras that follow the clip's object: two near views (near m away, three-quarter and side) and two
    close-ups (at least close m away, more for a large object): one on the far side of the object from the hand's palm,
    looking through it at the hand, and one a quarter turn from it, or in a two-hand scene the same view of the other
    hand's object. The close-ups mark the object's contacts with the hand and other objects (not the table): red where
    MuJoCo C has one (its state), yellow where the engine has one (the engine's state)."""
    m = mujoco.MjModel.from_xml_string(sc.xml)
    mv = mujoco.MjModel.from_xml_string(sc.viz_xml)
    for g in range(mv.ngeom):
        if (mujoco.mj_id2name(mv, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("terrain"):
            mv.geom_group[g] = 0
    mv.vis.global_.offwidth, mv.vis.global_.offheight = max(size[0], 640), max(size[1], 480)
    # the close-ups draw a copy of the clip model in which every moving body (hand and objects, both simulators) is
    # see-through, so the contact markers inside the finger shapes and behind the object show
    mc = mujoco.MjModel.from_xml_string(sc.viz_xml)
    mc.vis.global_.offwidth, mc.vis.global_.offheight = mv.vis.global_.offwidth, mv.vis.global_.offheight
    for g in range(mc.ngeom):
        if (mujoco.mj_id2name(mc, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("terrain"):
            mc.geom_group[g] = 0
        if mc.body_weldid[mc.geom_bodyid[g]] != 0:
            mc.geom_rgba[g, 3] = 0.25
    d, dc, dm = mujoco.MjData(mv), mujoco.MjData(mc), mujoco.MjData(m)
    r = mujoco.Renderer(mv, height=size[1], width=size[0])
    rc = mujoco.Renderer(mc, height=size[1], width=size[0])
    opt = mujoco.MjvOption()
    objs = [b for b in ("obj", "h2_obj") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) >= 0]
    terrain = bool(sc.meta.get("hfield"))   # (step 27: loose shapes on a heightfield, no hand)
    if not objs:   # the first and the last loose shape (in step 27's mixed scenes a sphere and a capsule)
        objs = [sc.obj_bodies[0]] + ([sc.obj_bodies[-1]] if len(sc.obj_bodies) > 1 else [])
    second = len(objs) > 1 and not terrain
    # (step 18) a jointed object body (door, drawer, lid ...): the second close-up follows it
    jointed = [b for b in sc.obj_bodies if m.jnt_type[m.body_jntadr[m.body(b).id]] != mujoco.mjtJoint.mjJNT_FREE]
    if not second and jointed:
        objs.append(jointed[0])
    nest = sc.meta.get("nest_view")   # (step 41) [body, words]: the second close-up follows a nested or stacked object
    if nest and not second and not jointed:
        objs.append(nest[0])
    oid = [m.body(b).id for b in objs]
    oid_all = {m.body(b).id for b in sc.obj_bodies}
    from .validate import body_pose
    # each followed object's own size: a close-up at least 1.6 times its bounding radius away
    size_of = [max(float(np.linalg.norm(m.geom_pos[g]) + m.geom_rbound[g]) for g in range(m.ngeom) if m.geom_bodyid[g] == i)
               for i in oid]

    palm = [m.body(p_).id if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, p_) >= 0 else -1
            for p_ in ("base_rz", "h2_base_rz")][:len(objs)]

    def contacts(q, body):
        """Contacts of body with anything but the static world (the hand's parts, other objects); on a heightfield
        (step 27) with the terrain too."""
        dm.qpos[:] = q
        mujoco.mj_forward(m, dm)
        out_ = []
        for i in range(dm.ncon):
            b1, b2 = m.geom_bodyid[dm.contact[i].geom[0]], m.geom_bodyid[dm.contact[i].geom[1]]
            if body in (b1, b2) and (terrain or m.body_weldid[b1 if b2 == body else b2] != 0):
                out_.append(dm.contact[i].pos.copy())
        return out_

    hand_ter = terrain and palm and palm[0] >= 0   # (steps 28, 30: a hand over a heightfield)
    ter_g = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("terrain")
             or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD}

    def hand_terrain(q):
        """Contacts of the hand (or robot) with the heightfield."""
        dm.qpos[:] = q
        mujoco.mj_forward(m, dm)
        out_ = []
        for i in range(dm.ncon):
            g1, g2 = dm.contact[i].geom[0], dm.contact[i].geom[1]
            o = g2 if g1 in ter_g else g1 if g2 in ter_g else -1
            if o >= 0 and m.body_weldid[m.geom_bodyid[o]] != 0 and m.geom_bodyid[o] not in oid_all:
                out_.append(dm.contact[i].pos.copy())
        return out_

    def facing(q, k):
        """Azimuth of a camera on the far side of object k from its hand's palm, looking at the palm."""
        if palm[k] < 0:
            return 135.0
        dm.qpos[:] = q
        mujoco.mj_kinematics(m, dm)
        v = dm.xpos[oid[k]] - dm.xpos[palm[k]]
        return float(np.degrees(np.arctan2(-v[1], -v[0])))

    def mark(pts, rgba, rad):
        s = rc.scene
        for p_ in pts:
            if s.ngeom >= s.maxgeom:
                break
            mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([rad, 0, 0]), p_,
                                np.eye(3).ravel(), np.array(rgba, np.float32))
            s.ngeom += 1

    # close-ups: az None = facing the palm through the object, "+90" = a quarter turn from that
    views = [("near, three-quarter", 0, near, 135, -25), ("near, side", 0, near, 90, -8),
             ("close-up, facing the palm" if palm[0] >= 0 else "close-up, the loose object", 0, close, None, -20),
             (("close-up, other hand", 1, close, None, -20) if second else
              (("close-up, another shape" if terrain else f"close-up, {nest[1]}" if nest else f"close-up, the {objs[1]}"), 1, close, 135, -30) if len(objs) > 1 else ("close-up, from the side", 0, close, "+90", -20))]
    if hand_ter:   # the fourth view follows the hand's contacts with the bumps (where none at a time, the nearest)
        views[3] = (sc.meta.get("ter_view", "close-up, fingers on the bumps"), -1, close, 135, -15)
        hits = {t: hand_terrain(ref[t, w]) for t in range(len(ref))}
        have = [t for t in hits if hits[t]]
    out = []
    for t in steps:
        d.qpos[:] = viz_state(mv, m, ref[t, w], eng[t, w])
        d.qvel[:] = 0
        mujoco.mj_forward(mv, d)
        dc.qpos[:] = d.qpos
        mujoco.mj_forward(mc, dc)
        e = "" if err is None else f"  apart {1e3 * err[t, w]:.1f} mm"
        row = []
        for name, k, dist, az, el in views:
            if k < 0:
                if have:
                    tn = min(have, key=lambda u: abs(u - t))
                    look = np.mean(hits[tn], axis=0)
                else:
                    look = body_pose(m, objs[0], ref[t, w][None])[0][0].copy()
                rc.update_scene(dc, camera(look, close, az, el), opt)
                mark(hand_terrain(ref[t, w]), (0.9, 0.08, 0.08, 0.45), 0.009)
                mark(hand_terrain(eng[t, w]), (1.0, 0.85, 0.0, 1.0), 0.006)
                row.append(label(Image.fromarray(rc.render()), f"{name}  t={t * scenes.CONTROL_DT:.2f}s{e}"))
                continue
            look = body_pose(m, objs[k], ref[t, w][None])[0][0].copy()
            is_close = dist == close
            if is_close:
                dist = max(close, 1.6 * size_of[k])
                az = facing(ref[t, w], k) + (90.0 if az == "+90" else 0.0)
            rr = rc if is_close else r
            rr.update_scene(dc if is_close else d, camera(look, dist, az, el), opt)
            if is_close:
                # (contact points lie inside the finger shapes: markers big enough to stick out; MuJoCo's red
                # translucent around the engine's smaller solid yellow, so agreement reads as yellow inside red)
                mark(contacts(ref[t, w], oid[k]), (0.9, 0.08, 0.08, 0.45), 0.009)
                mark(contacts(eng[t, w], oid[k]), (1.0, 0.85, 0.0, 1.0), 0.006)
            row.append(label(Image.fromarray(rr.render()), f"{name}  t={t * scenes.CONTROL_DT:.2f}s{e}"))
        out.append(row)
    r.close()
    rc.close()
    return out


def sheet(rows):
    """rows[time][view] -> image with views as rows and times as columns."""
    w, h = rows[0][0].size
    img = Image.new("RGB", (w * len(rows), h * len(rows[0])), "white")
    for i, row in enumerate(rows):
        for j, im in enumerate(row):
            img.paste(im, (i * w, j * h))
    return img


ORANGE, BLUE, GREEN = (224, 122, 41), (13, 79, 138), (31, 158, 84)


def legend_items(name):
    """The colours of a scene's clip: steps 1 and 2 (scenes.SHELL) draw MuJoCo's object orange and its pusher blue, the
    hand and robot scenes (scenes3.viz) MuJoCo's robot orange and its object blue; the engine is solid green."""
    if name.startswith("s39_"):   # (step 39's stiff copies are drawn as their base scenes)
        from .scenes import scenes39
        name = {scenes39.name(b): b for b in scenes39.BASES}.get(name, name)
    if name.startswith("s42_"):   # (and step 42's noslip copies)
        from .scenes import scenes42
        name = {scenes42.name(b): b for b in scenes42.BASES}.get(name, name)
    if name.startswith(("s1_", "s2_")):
        mj = ((ORANGE, "MuJoCo object"), (BLUE, "MuJoCo pusher"))
    elif name.startswith("s27_"):
        mj = ((BLUE, "MuJoCo shape"),)
    else:
        mj = ((ORANGE, "MuJoCo hand / robot"), (BLUE, "MuJoCo object"))
    return mj + ((GREEN, "NablaEngine (solid, 7% smaller)"),)


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def legend_strip(width, items, height=26):
    """One line under the 2 x 2 grid saying which colour is which simulator."""
    img = Image.new("RGB", (width, height), (250, 250, 248))
    d = ImageDraw.Draw(img)
    font = _font(14)
    x = 8
    for rgb, text in items:
        d.rectangle([x, 7, x + 12, 19], fill=rgb)
        d.text((x + 18, 5), text, fill=(20, 20, 30), font=font)
        x += 26 + int(d.textlength(text, font=font))
    return img


def grid(row, legend=None):
    w, h = row[0].size
    lh = 26 if legend else 0
    img = Image.new("RGB", (2 * w, 2 * h + lh), "white")
    for k, im in enumerate(row):
        img.paste(im, ((k % 2) * w, (k // 2) * h))
    if legend:
        img.paste(legend_strip(2 * w, legend, lh), (0, 2 * h))
    return img


def pick(z, spec):
    worst = [int(x) for x in z["worst"]]
    out = []
    for s in spec:
        if s == "worst":
            out.append(worst[0])
        elif s == "median":
            out.append(worst[len(worst) // 2])
        elif s == "moved":
            a = z["ref_qpos"]
            out.append(int(np.argmax(np.linalg.norm(a[-1, :, :3] - a[0, :, :3], axis=-1))))
        else:
            out.append(int(s))
    return list(dict.fromkeys(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene")
    p.add_argument("--gallery", nargs="*")
    p.add_argument("--name", default="gallery")
    p.add_argument("--dir", required=True)
    p.add_argument("--worlds", nargs="*", default=["0", "worst", "moved"])
    p.add_argument("--times", type=int, default=6)
    p.add_argument("--video", action="store_true")
    p.add_argument("--out")
    p.add_argument("--preview", help="write <scene>.typ.mp4, <scene>.worst.mp4 and <scene>.json (worlds, errors) here")
    p.add_argument("--close", action="store_true", help="with --preview: cameras following the object, with close-ups "
                                                        "marking its contacts (frames_close)")
    a = p.parse_args()
    if a.preview:
        import imageio
        import json
        out = Path(a.preview)
        out.mkdir(parents=True, exist_ok=True)
        src = Path(a.dir) / f"{a.scene}.npz"
        info_f = out / f"{a.scene}.json"
        if info_f.exists() and json.loads(info_f.read_text()).get("mtime") == src.stat().st_mtime:
            return
        sc = scenes.get(a.scene)
        z = np.load(src)
        ref, eng = z["ref_qpos"].astype(np.float64), z["eng_qpos"].astype(np.float64)
        T = ref.shape[0] - 1
        info = dict(scene=a.scene, mtime=src.stat().st_mtime, seconds=T * scenes.CONTROL_DT, clips={})
        for kind, w in zip(("typ", "worst"), (pick(z, ["median"])[0], pick(z, ["worst"])[0])):
            wr = imageio.get_writer(out / f"{a.scene}.{kind}.mp4", fps=25, macro_block_size=8, quality=6)
            # (--close plays at half speed: every control step at 25 frames per second, not every second one)
            fr = (frames_close if a.close else frames)(sc, ref, eng, w, range(0, T + 1, 1 if a.close else 2), size=(400, 300),
                                                       err=z["pos_err"])
            for row in fr:
                lg = legend_items(a.scene) + (((255, 30, 30), "MuJoCo contact"), ((255, 215, 0), "engine contact")) if a.close else legend_items(a.scene)
                wr.append_data(np.asarray(grid(row, legend=lg)))
            wr.close()
            info["clips"][kind] = dict(world=int(w), end_mm=float(1e3 * z["pos_err"][-1, w]),
                                       end_deg=float(np.degrees(z["rot_err"][-1, w])))
        info_f.write_text(json.dumps(info))
        print(a.scene, info["clips"], flush=True)
        return
    if a.gallery:
        out = Path(a.out or a.dir) / "render"
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for name in a.gallery:
            sc = scenes.get(name)
            z = np.load(Path(a.dir) / f"{name}.npz")
            ref, eng = z["ref_qpos"].astype(np.float64), z["eng_qpos"].astype(np.float64)
            T = ref.shape[0] - 1
            w = pick(z, a.worlds[:1] if a.worlds != ["0", "worst", "moved"] else ["worst"])[0]
            steps = np.linspace(0, T, a.times).round().astype(int)
            fr = frames(sc, ref, eng, w, steps, size=(360, 270), views=VIEWS[:1], err=z["pos_err"])
            rows.append([label(f[0], f"{name[3:]}  t={t * scenes.CONTROL_DT:.2f}s  apart {1e3 * z['pos_err'][t, w]:.4f} mm")
                         for f, t in zip(fr, steps)])
        wd, ht = rows[0][0].size
        img = Image.new("RGB", (wd * a.times, ht * len(rows)), "white")
        for i, row in enumerate(rows):
            for j, im in enumerate(row):
                img.paste(im, (j * wd, i * ht))
        img.save(out / f"{a.name}.jpg", quality=86)
        print("wrote", out / f"{a.name}.jpg", img.size)
        return
    sc = scenes.get(a.scene)
    z = np.load(Path(a.dir) / f"{a.scene}.npz")
    ref, eng = z["ref_qpos"].astype(np.float64), z["eng_qpos"].astype(np.float64)
    out = Path(a.out or a.dir) / "render"
    out.mkdir(parents=True, exist_ok=True)
    T = ref.shape[0] - 1
    for w in pick(z, a.worlds):
        steps = np.linspace(0, T, a.times).round().astype(int)
        sheet(frames(sc, ref, eng, w, steps, err=z["pos_err"])).save(out / f"{a.scene}_w{w}.jpg", quality=86)
        print(f"{a.scene} world {w}: end error {1e3 * z['pos_err'][-1, w]:.4f} mm, {np.degrees(z['rot_err'][-1, w]):.4f} deg",
              flush=True)
        if a.video:
            import imageio
            wr = imageio.get_writer(out / f"{a.scene}_w{w}.mp4", fps=25, macro_block_size=8, quality=7)
            for row in frames(sc, ref, eng, w, range(0, T + 1, 2), size=(320, 240), err=z["pos_err"]):
                wr.append_data(np.asarray(grid(row)))
            wr.close()


if __name__ == "__main__":
    main()
