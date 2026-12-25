"""Single-engine routing compatibility layer (forest engine only; legacy g1_engine/tree removed)."""
import weakref
from types import SimpleNamespace

import mujoco
from nablaengine import config

G1, FOREST = "g1", "forest"
ENV = "DK_ENGINE"
CHOICES = {"": "auto", "auto": "auto", "forest": "forest"}

_PREFER_FOREST = weakref.WeakSet()


def prefer_forest(m):
    """Mark model m as using forest-engine defaults (no default torso_link COM-offset body)."""
    _PREFER_FOREST.add(m)


def prefer_tree(m):
    """Removed legacy tree engine (g1_engine); always raises ValueError."""
    raise ValueError("engines.prefer_tree: the legacy tree engine (g1_engine) has been removed; use the forest engine")


def choice():
    """$DK_ENGINE as 'auto' or 'forest' (ValueError for removed 'tree'/'g1' or unknown values)."""
    v = (config.env.get(ENV) or "").strip().lower()
    if v in ("tree", "g1"):
        raise ValueError(f"${ENV}={config.env.get(ENV)!r}: the legacy tree engine (g1_engine) has been removed; use 'forest' or 'auto'")
    if v not in CHOICES:
        raise ValueError(f"${ENV}={config.env.get(ENV)!r}: one of forest, auto")
    return CHOICES[v]


def is_g1_class(m):
    """Body 1 has a free joint and every other body descends from it."""
    if m.nbody < 2 or m.body_jntnum[1] != 1 or m.jnt_type[m.body_jntadr[1]] != mujoco.mjtJoint.mjJNT_FREE:
        return False
    return all(int(m.body_rootid[b]) == 1 for b in range(1, m.nbody))


def default():
    """Default engine name ('forest')."""
    choice()
    return FOREST


def is_forest(m):
    """Always True (forest is the sole engine)."""
    choice()
    return True


def tree_defaults(m):
    """Whether model m gets the G1-class default COM-offset body (torso_link): True unless prefer_forest(m)."""
    return is_g1_class(m) and m not in _PREFER_FOREST


def name(m):
    """The engine name for model m ('forest')."""
    choice()
    return FOREST


def modules(m):
    """SimpleNamespace(adjoint, host, kinematics, model_hooks, source, step, tape, forest, name) of the engine."""
    choice()
    from nablaengine.engine.backward import adjoint, tape
    from nablaengine.engine.forward import host, step
    from nablaengine.components.bodies import kinematics
    from nablaengine.engine.assembly import model_hooks, source
    return SimpleNamespace(adjoint=adjoint, host=host, kinematics=kinematics, model_hooks=model_hooks, source=source,
                           step=step, tape=tape, forest=True, name=FOREST)


def require_forest(m, com_body, where, foot_pairs=None):
    """Validate model m against the forest engine capability rules; raises capability.UnsupportedModel on errors."""
    from nablaengine.model import capability
    return capability.require(m, foot_pairs, com_body, "forest", where)


def require(m, foot_pairs, com_body, where):
    """Validate model m against the engine capability rules; raises capability.UnsupportedModel on errors."""
    return require_forest(m, com_body, where, foot_pairs)
