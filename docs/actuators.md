# Actuator models

The model's MJCF actuators define the actuator force (MuJoCo's semantics). `init(actuator=...)` adds torque-speed
limits on top of it (`nablaengine.motor`, re-exported from `nablaengine.components.actuators.torque_speed`):

- `None` (default): the model's actuators as MuJoCo defines them;
- torque-speed limits: a preset (`"unitree_g1"`, `"mjlab_g1_dc"`), a `motor.MotorLimits`, a `{joint_regex: MotorCurve}`
  dict, or `motor.Actuators((joint_regex, motor.TorqueSpeed(curve)), ...)`. Details in [api.md](api.md), "Actuator
  models"; `motor_limits=` is a permanent alias of `actuator=`.

`info["actuator"]` is the option's key (`None` without one).

*(Note: the stateful BAM XL330 servo model from upstream was removed in this fork; MuJoCo muscles and stateful
activation dynamics remain supported automatically when present in the MJCF — see [equality.md](equality.md).)*

## Checks

- `scripts/components/actuators/motor_check.py`: torque-speed limits.
- `scripts/components/actuators/actuator_gains_check.py`: per-world `actuator_kp` / `actuator_kv`.
- `scripts/components/actuators/muscle_check.py`: MuJoCo muscles and activation dynamics.
