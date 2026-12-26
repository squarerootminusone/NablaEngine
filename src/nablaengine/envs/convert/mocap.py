"""Mocap bodies as state: the engine has no mocap input, so a mocap body that a weld or connect follows becomes a free
body too heavy to move, whose pose the environment writes into qpos (differentiable like any other state)."""
import xml.etree.ElementTree as ET

import mujoco

from .rewrite import _inline_includes

MASS = 1e10  # kg and kg m^2: a constraint force of 1 kN moves it by 1e-10 m in 40 ms


def mocap_to_free(xml, assets=None, mass=MASS):
    """(MJCF text, names) of xml with every mocap body as a free body at the end of the world body, in the source's
    order: qpos and qvel keep the source's layout and then hold 7 and 6 entries per mocap body (joint
    "<body>__free"). The body floats (gravcomp 1), and the Newton tolerance keeps the source's scale (meaninertia).
    Set its qpos to the target pose (unit quaternion) and its qvel to 0 where the source sets mocap_pos / mocap_quat."""
    root = _inline_includes(ET.fromstring(xml), assets := dict(assets or {}))
    m0 = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)
    world = root.findall("worldbody")
    found = [(w, b) for w in world for b in w.findall("body") if b.get("mocap") == "true"]
    if len(found) != m0.nmocap:
        raise ValueError(f"mocap_to_free: {len(found)} mocap bodies in the text, {m0.nmocap} in the model")
    names = []
    for w, b in found:
        if b.find("inertial") is not None or b.find("body") is not None or not b.get("name"):
            raise ValueError("mocap_to_free: a mocap body without a name, or with an inertial or child bodies")
        w.remove(b)
        b.attrib.pop("mocap")
        b.set("gravcomp", "1")
        b.insert(0, ET.Element("inertial", pos="0 0 0", mass=repr(mass), diaginertia=" ".join([repr(mass)] * 3)))
        b.insert(0, ET.Element("freejoint", name=f"{b.get('name')}__free"))
        world[-1].append(b)
        names.append(b.get("name"))
    if names:
        stat = root.find("statistic")
        stat = ET.SubElement(root, "statistic") if stat is None else stat
        stat.set("meaninertia", repr(float(m0.stat.meaninertia) * m0.nv / (m0.nv + 6 * len(names))))
    return ET.tostring(root, encoding="unicode"), names
