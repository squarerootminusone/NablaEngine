# Engine Scope and Features

NablaEngine generates CUDA code directly from a MuJoCo model using a single general-purpose engine (historically called
the **forest engine**). It supports both single-tree legged robots (G1, Go1, Go2, H1, Spot, Apollo, ...) and
multi-tree scenes (arms, dexterous hands with free objects, DMC and Brax tasks, hinge/slide roots, motors, Euler
integrators, and joint springs).

The legacy single-tree `g1_engine` backend was removed: `info["engine"]` is always `"forest"`, and `DK_ENGINE=tree`
raises `ValueError`. For a G1-class single-tree model, `init()` keeps the default `com_body="torso_link"` unless
overridden (or cleared with `nablaengine.model.topology.no_com_body(m)`).

## Interface and validation

- `jax_ffi.step` / `forward` / `backward` / `make_step` and `EnginePhysics`, with `qpos` `(B, nq)`, `qvel` and `warm`
  `(B, nv)`, `ctrl` `(B, nu)`, `friction` `(B,)`, and `com` `(B, info["com_words"])`.
- Read `info["com_layout"]` rather than assuming 3 `com` words: fixtures, terrain object slots, and per-world
  parameters are appended after the COM offset.
- Model validation runs before compilation: an unsupported model raises
  `nablaengine.model.capability.UnsupportedModel` (a `ValueError`) listing the failing codes. `DK_ALLOW_UNSUPPORTED`
  downgrades named codes to warnings for experiments.

## Supported model scope

| Feature | Support |
|---|---|
| Structure | any number of trees; free roots, hinges, slides; up to 128 bodies and 128 dofs (beyond 64: experimental) |
| Actuators | motors, position and velocity servos (affine bias), at most one per dof; tendon actuators; muscles and activation dynamics (experimental) |
| `ctrl` | clamped to `ctrlrange` (zero gradient where clamped) |
| Integrator | `implicitfast`, `euler` (with or without `eulerdamp`) |
| Passive forces | damping, armature, frictionloss (per-dof `solreffriction`/`solimpfriction`), joint springs, soft cubic springs (`DK_SOFT_JOINT`), gravity compensation, tendon stiffness/damping/armature |
| Joint limits | hinge and slide limits, each joint's own `solref` / `solimp` |
| Contact geoms | plane, sphere, capsule, box, cylinder, ellipsoid, convex mesh; every pair of these types; smooth surfaces (below) |
| Contact margins | MuJoCo's `margin` and `gap` (convex pairs: experimental) |
| Friction cone, condim | pyramidal, elliptic; condim 1, 3, 4, 6 (below); friction anchors (`DK_ANCHOR`) |
| Equalities, tendons | joint, connect and tendon equalities; fixed tendons; spatial tendons (experimental). See [equality.md](equality.md) |
| Noslip | yes (below) |
| Deformable objects | a soft force law per contact (`dent_law`), smooth sphere / hollow cylinder shape modes (`dent_modes`); below |
| `solref` | standard and direct forms (a mixed `solref` is refused, `T13`) |
| Contacts / rows per world | default 32 / 64 / 255 (by pair count), up to 511 contacts and 4,095 rows |
| Contact table | 12 words per contact (includes world forces) |
| Kinematics outputs | direct CUDA kernel on single-free-tree models; multi-tree models dispatch automatically via `queries/dynamics` |
| Per-world parameters | `PhysicsParams`: inertials, friction, damping, frictionloss, gravity, xfrc, `object_size`, `actuator_kp`/`actuator_kv`, `foot_offset`, `invweight0="per_world"` |

Condim 6 (rolling friction) runs with both cones, with one rolling coefficient per pair (`friction[3] = friction[4]`,
else `H17`). A condim-6 contact takes 10 pyramid rows (condim 4: 6) or 6 elliptic rows (condim 4: 4). Against condim 4,
forward + backward takes 1 to 3% longer on a hand scene, where giving condim 6 only to the floor pairs saves nothing,
and 11 to 27% on small scenes that are mostly contacts (GH200, float32, 1,024 worlds). Not with it: noslip, friction
anchors, `contact_surrogate`, `foot_wrench` queries, deformable objects, terrain object slots.
`envs.convert.to_engine(condim6_to=4)` (or `3`) converts the pairs to a smaller condim, with a warning.

Soft contact laws: a custom numeric `dent_law:<geom>` gives a geom's contacts the force `F = a depth^p` (triples of
partner radius, a, p; radius 0 is a flat partner), with both cones. A soft object that has to be held also needs friction
anchors (elliptic cone, `DK_ANCHOR=3`): without them it creeps at any load. What to expect, measured on a 5 mm rubber
cable in a tight slot:
- A capsule that is only partly on a box still has the full force of its two contacts, so a chain of capsules acts up to
  a link longer than it is: 5 mm with 8 mm links, 2 mm with 4 mm links.
- MuJoCo's soft cone presses a sliding contact harder the faster it slides, by `1 + mu b v / (k imp depth)`: at 5%
  squeeze 1.3 times at 10 mm/s and 2 times at 30 mm/s.
- The anchors' memory carries no gradient. Over one step the gradients are right; over 20 steps of holding they come out
  at half their size (cosine 0.72 with finite differences, 0.9999 without anchors).
- Hinges between light links under a tension T need an armature of about `4 T l h^2` (l the link's length, h the step).

Smooth surfaces: one shape for a whole link, such as a fingertip or a palm, as a signed-distance grid that follows the
link's mesh, hollows included (it need not be convex). In the MJCF it is a box around the link and a custom text
`nablaengine_surface_<geom>` with `FILE.npz LINK 1` (or `-1`: mirrored in y); the file's format is in
`contact/shapes/surface.py`. A surface collides with capsules, boxes and other surfaces, with up to 4 contacts a pair,
and equal links can share a grid. Of two surfaces the first geom gives the distance and the second the point, so the
thinner or sharper shape goes second. A box fixed to the world, such as a table, gives the distance itself. With
`object_size` an object's geom can have a list of surfaces (`FILE LINK 1; FILE LINK 1; ...`), and its on flag picks one
per world (1 the first). A list may have thousands; their grids then go to a file beside the library. MuJoCo has no such
shape, so parity step 54 gives MuJoCo C this one as a collision function (`parity/hoi/surfaces.py`) and compares everything after the contact, gradients included; the contacts themselves are
checked against MuJoCo C's own on shapes both know. Inside a part thinner than the contact is deep the grid's direction
turns over, so past its middle the other shape's skin gives the direction. On skin that is flat for the other shape a
contact point stays on a 1 mm raster of its shape's frame, so it moves with that shape. A fixed box has 3 mm round edges
for a surface. Not with it: terrain, planes and spheres. Models without surfaces keep their results bit for bit.

The engine does not take ball joints, more than 128 bodies or dofs, or height fields as contact-pair geoms. Height
fields go through a terrain build ([terrain.md](terrain.md)), or
`envs.convert.to_engine(drop_types=(mjGEOM_HFIELD,))` drops their pairs where they are decoration. `to_engine` freezes
mocap bodies at their model pose; `envs.convert.mocap_to_free` makes them part of the state instead
([equality.md](equality.md)).

The interface defaults for `substeps` / `iterations` (4 / 10) are mjlab's. For other models pass
`iterations=m.opt.iterations` and the model's own control step.

## Features

Nothing has to be switched on for these: the model's fields are what the engine simulates.

### Velocity servos

MuJoCo's `<velocity kv>`, with or without `forcerange`. Gradients at the forcerange follow `clamp_kv`
(`make_step(clamp_kv=)`): the default 1 gives the exact derivative of the clamped force, 0 keeps the `kv` term on a
clamped actuator (a surrogate). Measured with `clamp_kv=1`: gradients against float64 MuJoCo C, relative error at most
5.7e-5.

### Joint dry friction

`dof_frictionloss` rows with each dof's own `solreffriction` / `solimpfriction`, forward and gradients. Set it in the
model (`m.dof_frictionloss[i]`, `m.dof_solref[i]`, `m.dof_solimp[i]`, or the joint's MJCF attributes). The gradient is
exact for the stick / slip pattern the forward took; it jumps when a row changes between sticking and sliding. Not with
noslip or `invweight0="per_world"`. Measured on the G1 with leg frictionloss: `qvel` against MuJoCo Warp, median
relative error 1.6e-6.

### Per-world frictionloss (experimental)

`PhysicsParams` fields `dof_frictionloss` (`nv`), `frictionloss_solref` (2) and `frictionloss_solimp` (4), with
gradients ([api.md](api.md), "Per-world physics parameters").

### Standalone free bodies

A free body without jointed children (a manipulated object) gets MuJoCo's implicit gyroscopic term under `implicitfast`,
forward and gradients. Per-world inertials on such a body are not used in this term.

### Contact margins

MuJoCo's pair `margin` and `gap`: a contact is a constraint while `dist < margin`. Supported on the analytic pairs
(plane against sphere, capsule, ellipsoid, cylinder or box; sphere-sphere, sphere-capsule, capsule-capsule,
sphere-cylinder). Refused (`T10`): margins with a terrain build, noslip or `contact_surrogate`, and two pairs of the
same geoms with different margins.

### Convex-pair margins (experimental)

Margins on sphere-box, capsule-box, box-box, plane-mesh and the other convex pairs. A box-box margin on a G1-class
model is refused.

### Contact-gradient surrogates (experimental)

Backward-only relaxations for contact-rich scenes: `init(contact_surrogate=True)`, then `cone_mu` and `impulse_clip` on
`make_step` / `step` / `backward`. The defaults give the exact adjoint. Pyramidal cone only. See [api.md](api.md).

### Convex contacts of flat cylinders

A float32 build searches convex contacts in float64 forward and in float32 backward. A cylinder that lies flat on a box
has no unique contact points: the two searches end on different points of its rim, and gradients can grow without bound
over a few substeps. Two custom numerics of the model, for the backward pass only (the forward is unchanged):

- `nablaengine_convex_grad64` = 1: the backward search in float64 too, for every convex pair.
- `nablaengine_flat_cylinder` = a tilt in rad (0.1 for a puck): while a cylinder stands on its flat end on a box face,
  tilted less than that, its contact points stay fixed on it in the derivative.

## Large models (experimental)

The engine takes models with up to 128 dofs and 128 bodies (world included) with no switch. Models with 65 to 128 dofs
or more than 64 bodies are experimental:

- beyond 64 dofs, `M` and the Newton Hessian are factored on their sparsity patterns or by a blocked dense factor
  (`DK_NV128_*`, [configuration.md](configuration.md)). The blocked factor is used where the Hessian's factor would be
  more than 75% full, as with two arms that can touch each other (71 dofs, 90% full);
- a model with many resting contacts may need `init(max_contacts=..., max_rows=...)`;
- not available beyond 64 bodies: direct kinematics outputs, full `invweight0="per_world"` (`invweight0="per_world_mass"` works up to 128 bodies), noslip.

Measured: exact-mode gradients against float64 MuJoCo C, median relative error 1e-4 to 3e-4 on 65- and 113-dof scenes.

### Contact supports

A contact's support (the dofs on one of its two bodies' chains) may have up to 32 dofs (`T11`).

### Models of 49 to 64 dofs: `DK_FOREST_CHOL_BLK`

By default (`auto`) models with `49 <= nv <= 64` factor `M` and the Newton Hessian with the register-blocked dense factor
used beyond 64 dofs; `1` uses it from 44 dofs, `0` turns it off. Faster on V100 from 44 dofs (forward 0.85x at 48 dofs,
0.21x at 64). On a GH200, a training update of a G1 with two hands (64 dofs) takes 0.66x the time; on an RTX PRO 6000, a
step of an arm, a hand and loose boxes (60 dofs) 0.63x. From 49 dofs the results are bitwise those of `0`; at 44 to 48
dofs they are equal to float rounding.

### Capacity diagnostics (experimental)

`init(..., capacity_diag=True)`, then `contacts_found, rows_needed = jax_ffi.capacity_counts(info)` gives per world the
contacts and constraint rows a scene needs, to size `max_contacts` / `max_rows`. Results are bitwise those of a build
without it.

## Noslip

A model with `opt.noslip_iterations > 0` gets MuJoCo's noslip post-pass, forward and gradients. The model options are
the API (`noslip_iterations`, `noslip_tolerance`). `init(noslip_pairs=...)` restricts the pass to chosen pairs (pair
indices or names, `(body, body)` or `(geom, geom)` name pairs, or `"objects"`: the pairs between a free, unactuated
object and another non-world body).

Limits: pyramidal or elliptic cone; no equality constraints, tendons, terrain, motor limits, margins or
contact-gradient surrogates. The backward costs about twice the plain one. Measured on a standing G1: `qvel` against
float64 MuJoCo C, median relative error 1.1e-5.

## Terrain

Terrain builds (`init(terrain=)`, `set_terrain`, `raycast`, object slots, `nablaengine.sensors`) support single-tree
models with fixtures, sphere-box / capsule-box pairs, moving object slots, slot and terrain materials, and sand
([terrain.md](terrain.md), [sensors.md](sensors.md)).

## Environment variables

See [configuration.md](configuration.md) for all `DK_*` build and runtime switches (`DK_FP64`, `DK_ANCHOR`,
`DK_ADJ_GEOM_POOL`, `DK_DEFER_BOX`, `DK_MAXCON`, `DK_FIXTURES`, etc.).

## Checks

Check scripts under `scripts/` mirror `src/nablaengine/`:

- `scripts/verify.sh`, `scripts/engine/engine_step_check.py`, `scripts/contact/gradients/gradient_check.py`: core forward and
  gradient checks.
- `scripts/components/`: actuators, bodies, joints, tendons, and equality checks.
- `scripts/contact/`: shapes, friction, margin, terrain, and contact-gradient checks.
- `scripts/engine/` and `scripts/queries/`: capacity, large-model (`nv128`), dynamics, and distance-query checks.
