"""Step 20: the hands of step 3 grasp handles of jointed objects. The hand comes in from -y, closes on a vertical
handle standing at the origin (as it would on a standing can), moves along y and lets go:

  drawer_pull  the drawer stands shut (0 to 1 cm open); the hand pulls it 4 to 10 cm open; a cube inside slides along;
  drawer_push  the drawer stands 6 to 10 cm open; the hand pushes it shut, stopping 0 to 1.5 cm short of the cabinet's
               back wall (the hand's base servo is stiff: pushing into the stop would be a vice, not a test);
  door_push    a door on a vertical hinge 15 cm to the right of its handle (+x: the Shadow forearm runs off to -x, and
               with the hinge on that side it met the hinge post first); the hand pushes it 4 to 9 cm open, away from
               itself, into a cube standing behind it.

The handle (a capsule from 1.8 to 16.2 cm up, two standoffs to the panel, 4 cm of room behind it for the fingers) is
part of the jointed body. Geoms are placed by positions and sizes only: the hand files set <compiler angle="radian">.
"""
import xml.etree.ElementTree as ET
import zlib

import numpy as np

from .scenes3 import hand_scene

STATIC = 'rgba="0.55 0.57 0.62 1" friction="0.8 0.005 0.0001"'
PART = 'rgba="0.88 0.48 0.16 1" friction="0.8 0.005 0.0001"'
HANDLE_R = 0.013
TARGET = dict(radius=HANDLE_R, z=0.09)


def _handle(ly):
    """Handle geoms in a body whose panel front face is at local y = ly (< 0 side faces the hand), handle at y = ly - 0.053."""
    hy = ly - 0.053
    sy = (ly + hy) / 2
    return (f'<geom name="handle" type="capsule" size="{HANDLE_R} 0.059" pos="{{x}} {hy} 0.09" mass="0.05" {PART}/>'
            f'<geom name="stand_lo" type="box" size="0.006 {(ly - hy) / 2:.4f} 0.006" pos="{{x}} {sy:.4f} 0.035" mass="0.01" {PART}/>'
            f'<geom name="stand_hi" type="box" size="0.006 {(ly - hy) / 2:.4f} 0.006" pos="{{x}} {sy:.4f} 0.145" mass="0.01" {PART}/>')


# drawer: body origin at (0, 0.233, 0), slide along -y (the value is how far it stands open); front panel face at
# world y 0.053, so the handle stands at y 0; at 0 the drawer's back is 5 mm from the cabinet's back wall
DRAWER = (f'''<body name="drawer" pos="0 0.233 0"><joint name="drawer" type="slide" axis="0 -1 0" damping="0.5"/>
  <geom name="dr_floor" type="box" size="0.09 0.105 0.004" pos="0 -0.063 0.014" mass="0.2" {PART}/>
  <geom name="dr_front" type="box" size="0.095 0.006 0.045" pos="0 -0.174 0.056" mass="0.1" {PART}/>
  <geom name="dr_back" type="box" size="0.09 0.004 0.03" pos="0 0.038 0.044" mass="0.05" {PART}/>
  <geom name="dr_left" type="box" size="0.004 0.105 0.03" pos="-0.086 -0.063 0.044" mass="0.05" {PART}/>
  <geom name="dr_right" type="box" size="0.004 0.105 0.03" pos="0.086 -0.063 0.044" mass="0.05" {PART}/>
  ''' + _handle(-0.180).format(x=0) + '</body>')
CABINET = [f'<geom name="cab_floor" type="box" size="0.10 0.13 0.005" pos="0 0.18 0.005" {STATIC}/>',
           f'<geom name="cab_back" type="box" size="0.10 0.005 0.05" pos="0 0.285 0.05" {STATIC}/>',
           f'<geom name="cab_left" type="box" size="0.005 0.13 0.05" pos="-0.105 0.18 0.05" {STATIC}/>',
           f'<geom name="cab_right" type="box" size="0.005 0.13 0.05" pos="0.105 0.18 0.05" {STATIC}/>']

# door: hinge about -z at (0.15, 0.057), the door 18 cm wide, 16 cm tall, 8 mm thick; front face at world y 0.053;
# a positive angle swings it away from the hand
DOOR = (f'''<body name="door" pos="0.15 0.057 0"><joint name="door" type="hinge" axis="0 0 -1" limited="true" range="-1.7453 1.7453" damping="0.01"/>
  <geom name="door" type="box" size="0.09 0.004 0.08" pos="-0.09 0 0.088" mass="0.3" {PART}/>
  ''' + _handle(-0.004).format(x=-0.15) + '</body>')
DOOR_STATIC = [f'<geom name="post" type="cylinder" size="0.006 0.085" pos="0.165 0.057 0.085" {STATIC}/>']


def _edit(bodies, statics):
    def edit(xml):
        root = ET.fromstring(xml)
        wb = root.find("worldbody")
        for g in statics:
            wb.append(ET.fromstring(g))
        wb.append(ET.fromstring(bodies))
        return ET.tostring(root, encoding="unicode")
    return edit


def _draws(name, B=64):
    """Per-world draws shared by the hand's path and the start state."""
    r = np.random.default_rng(zlib.crc32(name.encode()) + 20)
    if name.endswith("drawer_pull"):
        start = r.uniform(0.0, 0.01, B)
        return start, r.uniform(0.04, 0.10, B)
    if name.endswith("drawer_push"):
        start = r.uniform(0.06, 0.10, B)
        return start, -(start - r.uniform(0.0, 0.015, B))
    return r.uniform(-3, 3, B), -r.uniform(0.04, 0.09, B)


def _place(name, start):
    def place(q, m, rng, jadr):
        B = len(q)
        a = jadr("obj")
        yaw = rng.uniform(0, 2 * np.pi, B)
        q[:, a + 3:a + 7] = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
        if "drawer" in name:
            q[:, jadr("drawer")] = start
            q[:, a] = rng.uniform(-0.03, 0.03, B)
            q[:, a + 1] = 0.17 - start + rng.uniform(-0.04, 0.04, B)
            q[:, a + 2] = 0.018 + 0.03 + 0.001
        else:
            q[:, jadr("door")] = np.radians(start)
            q[:, a] = rng.uniform(0.02, 0.07, B)
            q[:, a + 1] = 0.061 + 0.043 + rng.uniform(0.003, 0.015, B)   # (0.043: a 6 cm cube's half-diagonal at any yaw)
            q[:, a + 2] = 0.031
    return place


SPECS = {
    "drawer_pull": (DRAWER, CABINET, ("drawer",), "closes on a drawer's handle and pulls it 4 to 10 cm open, a cube inside"),
    "drawer_push": (DRAWER, CABINET, ("drawer",), "closes on the handle of a drawer standing open and pushes it shut, a cube inside"),
    "door_push": (DOOR, DOOR_STATIC, ("door",), "closes on a door's handle and pushes the door open into a cube standing behind it"),
}


def stage20():
    S = {}
    for h, hn in (("shadow", "Shadow hand"), ("inspire", "Inspire hand")):
        for k, (bodies, statics, extra, what) in SPECS.items():
            n = f"s20_{h}_{k}"

            def make(n=n, h=h, bodies=bodies, statics=statics, extra=extra, what=f"{hn} {what}"):
                start, dist = _draws(n)
                if "drawer" in n:
                    hy = -start
                else:
                    th = np.radians(start)
                    hy = 0.057 + 0.15 * np.sin(th) - 0.057 * np.cos(th)
                return hand_scene(n, h, "cube", kind="pull", target=dict(TARGET, y=hy), pull=dist, edit=_edit(bodies, statics),
                                  place=_place(n, start), extra_bodies=extra, stage=20, what=what)
            S[n] = make
    return S
