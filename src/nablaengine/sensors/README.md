# GPU Raycasting & Perception Sensors

- `rays/raycore.{py,cuh}`, `rays/jax_rays.py`: core software GPU raycaster (used by NablaPO `tasks/terrain`).
- `rays/optix/` († extended): OptiX hardware RT-core raytracing backend.
- `gradients/` († extended): differentiable first-order ray-depth gradients.
- `cameras.py`, `robot_mesh.py`, `g1.py` († extended): robot camera/LiDAR rigs and G1 sensor wrapper.
