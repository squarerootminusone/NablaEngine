# Actuators († extended MuJoCo)

Opt-in actuator models beyond standard MJCF PD servos (unused in SuperPlay/NablaPO):
- `muscle.{py,cuh}`: Hill-type muscle curves and stateful activation dynamics.
- `gains.py`: per-world `actuator_kp` / `actuator_kv` randomization.
- `torque_speed/`: motor torque-speed curve limits (`MotorCurve`, `MotorLimits`).
