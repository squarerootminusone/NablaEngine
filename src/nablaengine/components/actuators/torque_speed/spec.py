"""Actuator models on top of the model's MJCF actuators (opt-in): init(actuator=...) of nablaengine.jax_ffi and
jax_ffi.EnginePhysics."""

from dataclasses import dataclass

from nablaengine.components.actuators.torque_speed.motor import PRESETS, MotorCurve, MotorLimits

__all__ = ["Actuators", "Spec", "TorqueSpeed", "resolve"]


@dataclass(frozen=True)
class TorqueSpeed:
    """Torque-speed limits of one motor type (nablaengine.motor.MotorCurve) on the joints its pattern matches."""
    curve: MotorCurve


class Actuators:
    """Actuator models by joint: Actuators((joint-name regular expression, model), ...), model a TorqueSpeed
    (a bare MotorCurve is taken as TorqueSpeed); each actuated joint takes the first pattern that matches its name in
    full. name: the build key's label (as MotorLimits.name)."""

    def __init__(self, *entries, name="custom"):
        out = []
        for e in entries:
            if not (isinstance(e, tuple) and len(e) == 2 and isinstance(e[0], str)):
                raise TypeError(f"Actuators: entries are (joint regex, model) pairs, not {e!r}")
            p, mdl = e
            if isinstance(mdl, MotorCurve):
                mdl = TorqueSpeed(mdl)
            if not isinstance(mdl, TorqueSpeed):
                raise TypeError(f"Actuators: the model of {p!r} must be a TorqueSpeed or a MotorCurve, not "
                                f"{type(mdl).__name__}")
            out.append((p, mdl))
        if not out:
            raise ValueError("Actuators: no entries")
        self.entries, self.name = tuple(out), str(name)

    def __repr__(self):
        return f"Actuators({', '.join(repr(e) for e in self.entries)}, name={self.name!r})"


@dataclass(frozen=True)
class Spec:
    """A resolved actuator option: motor (a MotorLimits: torque-speed limits)."""
    motor: MotorLimits = None

    def key(self, m):
        """The build's info["actuator"]: MotorLimits.key(m) for torque-speed limits (= info["motor_limits"])."""
        return self.motor.key(m)


def _from_kind(d, where):
    d = dict(d)
    kind = d.pop("kind")
    if kind in ("torque_speed", "motor_limits"):
        if set(d) - {"curves", "name", "require_all"}:
            raise TypeError(f"{where}={{'kind': {kind!r}, ...}}: keys curves, name, require_all")
        c = d.get("curves")
        return Spec(motor=MotorLimits(curves=tuple(c.items()) if isinstance(c, dict) else tuple(c),
                                      name=d.get("name", "custom"), require_all=d.get("require_all", True)))
    raise ValueError(f"{where}: unknown kind {kind!r} (expected 'torque_speed')")


def _from_actuators(a):
    ts = [(p, x.curve) for p, x in a.entries if isinstance(x, TorqueSpeed)]
    return Spec(motor=MotorLimits(curves=tuple(ts), name=a.name))


def resolve(actuator=None, motor_limits=None, where="actuator"):
    """The Spec of init's actuator= / motor_limits= (aliases; both given raises ValueError), None for none. Accepts
    None / False, a preset name ("unitree_g1", "mjlab_g1_dc"), a MotorLimits, a TorqueSpeed (every actuated joint),
    a {joint regex: MotorCurve | TorqueSpeed} dict, a {"kind": "torque_speed", ...} dict, an Actuators or a Spec."""
    a_off, m_off = actuator is None or actuator is False, motor_limits is None or motor_limits is False
    if not a_off and not m_off:
        raise ValueError(f"{where}: actuator= and motor_limits= are aliases; give one of them, not both")
    x, name = (motor_limits, "motor_limits") if a_off else (actuator, "actuator")
    if x is None or x is False:
        return None
    if isinstance(x, Spec):
        return x
    if isinstance(x, MotorLimits):
        return Spec(motor=x)
    if isinstance(x, str):
        if x not in PRESETS:
            raise ValueError(f"{name}={x!r}: one of {sorted(PRESETS)}, a MotorLimits, an Actuators or a dict")
        return Spec(motor=PRESETS[x])
    if isinstance(x, TorqueSpeed):
        return Spec(motor=MotorLimits(curves=((r".*", x.curve),)))
    if isinstance(x, Actuators):
        return _from_actuators(x)
    if isinstance(x, dict):
        if "kind" in x:
            return _from_kind(x, name)
        if all(isinstance(v, MotorCurve) for v in x.values()):
            return Spec(motor=MotorLimits(curves=tuple(x.items())))
        return _from_actuators(Actuators(*x.items()))
    raise TypeError(f"{name}: None, a preset name, a MotorLimits, a TorqueSpeed, an Actuators or a dict, "
                    f"not {type(x).__name__}")
