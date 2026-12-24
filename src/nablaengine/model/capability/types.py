"""Shared constants, report types, and MuJoCo inspection helpers for nablaengine.model.capability."""
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

ALLOW_VAR = "DK_ALLOW_UNSUPPORTED"
COM_BODY = "torso_link"
SCOPES = {"forward": ("forward",), "engine": ("forward", "adjoint"), "kinematics": ("kinematics",),
          "forest": ("forest",)}
J, G, T = mujoco.mjtJoint, mujoco.mjtGeom, mujoco.mjtTrn
GEOM_CODE = {int(G.mjGEOM_PLANE): 0, int(G.mjGEOM_SPHERE): 1, int(G.mjGEOM_CAPSULE): 2, int(G.mjGEOM_BOX): 3,
             int(G.mjGEOM_CYLINDER): 5, int(G.mjGEOM_MESH): 6, int(G.mjGEOM_ELLIPSOID): 7}
FORWARD_TYPES = {0, 1, 2, 3, 5, 6}
ADJOINT_TYPES = {0, 1, 2}
FOREST_TYPES = {0, 1, 2, 3, 5, 6, 7}
FOREST_CONDIM = {1, 3, 4}
DISPATCHED = {(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (2, 2), (2, 3), (3, 3),
              (0, 5), (1, 5), (1, 3), (2, 5), (5, 5), (3, 5),
              (0, 6), (1, 6), (2, 6), (3, 6), (5, 6), (6, 6)}
CONTACTS_PER_PAIR = {(0, 1): 1, (0, 2): 2, (0, 3): 4, (1, 1): 1, (1, 2): 1, (2, 2): 2, (2, 3): 2, (3, 3): 8,
                     (0, 5): 4, (1, 5): 1, (1, 3): 1, (2, 5): 4, (5, 5): 4, (3, 5): 4, (0, 6): 4, (1, 6): 1, (2, 6): 4,
                     (3, 6): 4, (5, 6): 4, (6, 6): 4}
D, E = mujoco.mjtDisableBit, mujoco.mjtEnableBit
DISABLE_OK = (D.mjDSBL_SENSOR, D.mjDSBL_EULERDAMP, D.mjDSBL_AUTORESET, D.mjDSBL_MIDPHASE, D.mjDSBL_ISLAND,
              D.mjDSBL_FILTERPARENT, D.mjDSBL_CLAMPCTRL)
DISABLE_OK_NO_BOX = (D.mjDSBL_NATIVECCD, D.mjDSBL_MULTICCD)
DISABLE_NOOP = (D.mjDSBL_SPRING, D.mjDSBL_DAMPER, D.mjDSBL_EQUALITY)
ENABLE_OK = (E.mjENBL_ENERGY, E.mjENBL_FWDINV, E.mjENBL_INVDISCRETE)
CTRLSPEC_OK = (0, int(mujoco.mjtCtrlInput.mjINPUT_POS))
_UNSET = object()


def _bits(flags, enum):
    return [k for k, v in enum.__members__.items() if not k.startswith("mjN") and flags & int(v)]


def _mask(members):
    out = 0
    for v in members:
        out |= int(v)
    return out


def _short(v, n=160):
    s = str(v)
    return s if len(s) <= n else s[:n - 3] + "..."


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


@dataclass(frozen=True)
class Finding:
    code: str
    status: str
    what: str
    value: object = None
    scopes: tuple = ("forward",)
    applies: bool = True

    def line(self):
        v = "" if self.value is None else f" [{_short(self.value)}]"
        return f"{self.code:5s} {self.status:5s} {self.what}{v}"


class CapabilityReport:
    """The findings of check() for one model and scope."""

    def __init__(self, scope, findings):
        self.scope, self.findings = scope, list(findings)

    def _of(self, status):
        return [f for f in self.findings if f.applies and f.status == status]

    def errors(self):
        return self._of("error")

    def warnings(self):
        return self._of("warn")

    def infos(self):
        return self._of("info")

    def codes(self, status="error"):
        return sorted({f.code for f in self._of(status)})

    def ok(self):
        return not self.errors()

    def table(self, all_rows=False):
        """One line per finding that applies and is not ok (all_rows: every finding)."""
        rows = [f for f in self.findings if all_rows or (f.applies and f.status != "ok")]
        return "\n".join(f.line() + ("" if f.applies else "  (other scope)") for f in rows)

    def summary(self):
        return (f"scope {self.scope}: {len(self.errors())} errors {self.codes('error')}, {len(self.warnings())} "
                f"warnings {self.codes('warn')}, {len(self.infos())} infos {self.codes('info')}")

    def to_dict(self):
        return dict(scope=self.scope, errors=self.codes("error"), warnings=self.codes("warn"), infos=self.codes("info"),
                    findings=[{k: (_jsonable(v)) for k, v in asdict(f).items()} for f in self.findings])


class UnsupportedModel(ValueError, AssertionError):
    """A model the engine does not support (capability errors)."""

    def __init__(self, report, context=""):
        self.report = report
        lines = "\n  ".join(f.line() for f in report.errors())
        eng = "the forest engine" if report.scope == "forest" else "the engine"
        super().__init__(f"nablaengine: the model is not supported by {eng}{' (' + context + ')' if context else ''}"
                         f": {report.summary()}\n  {lines}\n(nablaengine.model.capability documents the codes; "
                         f"${ALLOW_VAR}=<codes> overrides them, for experiments only)")


def filter_pairs(m):
    """Geom pairs that MuJoCo's broadphase lets collide besides the explicit <pair>s."""
    ex = {int(s) for s in m.exclude_signature} if m.nexclude else set()
    explicit = {frozenset((int(a), int(b))) for a, b in zip(m.pair_geom1, m.pair_geom2)}
    filt_parent = not (m.opt.disableflags & int(D.mjDSBL_FILTERPARENT))
    g = [i for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i]]
    out = []
    for a in range(len(g)):
        for b in range(a + 1, len(g)):
            g1, g2 = g[a], g[b]
            if not ((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1])):
                continue
            w1, w2 = int(m.body_weldid[m.geom_bodyid[g1]]), int(m.body_weldid[m.geom_bodyid[g2]])
            if w1 == w2:
                continue
            p1, p2 = int(m.body_weldid[m.body_parentid[w1]]), int(m.body_weldid[m.body_parentid[w2]])
            if filt_parent and w1 and w2 and (p1 == w2 or p2 == w1):
                continue
            b1, b2 = sorted((int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])))
            if (b1 << 16) + b2 in ex or frozenset((g1, g2)) in explicit:
                continue
            out.append((g1, g2))
    return out


def collision_geoms(m):
    return sorted({int(g) for g in m.pair_geom1} | {int(g) for g in m.pair_geom2})


def _pair_codes(m, p):
    a, b = int(m.geom_type[m.pair_geom1[p]]), int(m.geom_type[m.pair_geom2[p]])
    return tuple(sorted((GEOM_CODE.get(a, -1), GEOM_CODE.get(b, -1))))


def _name(m, objtype, i):
    return mujoco.mj_id2name(m, objtype, int(i)) or str(int(i))


def _children(m):
    nb = int(m.nbody)
    parent = [int(x) for x in m.body_parentid]
    children = [[] for _ in range(nb)]
    for b in range(1, nb):
        children[parent[b]].append(b)
    return parent, children
