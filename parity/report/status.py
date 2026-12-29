"""Build the NablaEngine status page (site/index.html): MuJoCo C parity per step and scene, speed, engine changes.

  python3 parity/report/status.py        # from the repo root; then publish parity/report/site

Inputs: parity/results/<sha12>-fp<0|1>-w<worlds>[-q<k>]-<mode>.json (summarize.py output), parity/results/bench-<sha12>.json,
and git (the src/ tree each commit builds). Results attach to commits by the
tree of src/, so a commit that only changes tools or parity/ still shows its engine's results. For each step the page
takes the newest run on main's first-parent history and says which merge tag that engine is.
"""
import functools
import hashlib
import html
import json
import re
import statistics
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).parent
# the page's icon: a nabla (downward triangle) on the accent colour, as favicon and next to the title
ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" fill="#23467a"/>'
        '<path d="M14 18h36L32 50z" fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round"/>'
        '<path d="M24 24h16L32 40z" fill="#1f9e54"/></svg>')
ROOT = HERE.parents[1]
RES = ROOT / "parity" / "results"
esc = html.escape

# What main adds to sailab-ai's NablaEngine, in merge order. Each entry: tag, name, when it applies, upstream PR, and
# what it changed as Before / Now / Gradients / Note (leave out a part that does not apply; numbers from runs only).
CHANGES = [
    dict(tag="m0", name="Primitive pairs follow MuJoCo C", applies="always", up="PR #7",
         before="A few primitive pairs (plane–cylinder, capsule–box, sphere–capsule, plane–capsule) used formulas that differ from MuJoCo C's",
         now="Closer to MuJoCo C: these pairs give MuJoCo C's contacts"),
    dict(tag="m0", name="Convex pairs follow MuJoCo C", applies="meshes, cylinders, ellipsoids", up="PR #8",
         before="Mesh, cylinder and ellipsoid contacts used upstream's own convex routine",
         now="Closer to MuJoCo C: they use MuJoCo C's convex collision, with its tolerances"),
    dict(tag="m0", name="Double precision", applies="opt-in", up="PR #9 (draft)",
         before="Float32 only",
         now="New: the whole engine can run in double precision (every result on this page does)"),
    dict(tag="m1", name="Per-world time step", applies="opt-in",
         before="One time step for every world",
         now="New: each world can have its own time step"),
    dict(tag="m1", name="Friction anchor", applies="opt-in",
         before="Sliding contacts had no anchor",
         now="New: an anchored friction mode"),
    dict(tag="m2", name="Plane against box as MuJoCo C", applies="boxes on planes",
         before="A box on a plane could get more contacts than MuJoCo C gives it",
         now="Fix: at most 4 contacts, as in MuJoCo C"),
    dict(tag="m3", name="Objects per world", applies="per model",
         before="Every world in a batch held the same object",
         now="New: each world can hold a different object (shape, mass, inertia)"),
    dict(tag="m4–m6", name="Heightfields as MuJoCo C", applies="heightfields",
         before="Terrain did not match MuJoCo C, and several shape types could not touch terrain at all",
         now="New and closer to MuJoCo C: terrain matches MuJoCo C and works with every shape type, gradients included"),
    dict(tag="m7", name="Curved-shape gradients", applies="ellipsoid contacts",
         before="Gradients of an ellipsoid touching a sphere, capsule or ellipsoid were right in 98.8% of directions",
         now="Fix: 100% right; also, models of 55–64 joints fit in fast memory in double"),
    dict(tag="m8", name="Contact gradient crash", applies="every build",
         before="One scene with converged collision crashed the gradient kernel",
         now="Fix: no crash, and the scene passes"),
    dict(tag="m9", name="Terrain on large models", applies="heightfield scenes",
         before="Terrain only on models with up to 2,048 possible contact pairs",
         now="New: terrain on larger models (two hands at a bumpy table now run and pass)"),
    dict(tag="m10", name="Faster contact gradients", applies="every build",
         before="Cylinder and box-box contact gradients ran on one GPU thread",
         now="Faster: they use the whole warp, so the backward pass is 2.2× faster with cylinders and 1.5× with a cube; also new, capsule-shaped objects"),
    dict(tag="m11", name="Gradient checks of large mesh scenes", applies="convex contacts",
         before="Gradient checks of large mesh scenes ran out of memory and did not start",
         now="Fix: they start and run"),
    dict(tag="m12", name="More than 256 shapes", applies="large models",
         before="At most 256 collision shapes per model",
         now="New: more than 256 (terrain scenes still stop at 254)"),
    dict(tag="m13", name="Speed switches for P2P training", applies="opt-in",
         before="P2P training with cylinder handles took 458 ms per update at 1,024 worlds",
         now="Faster (perf patch, same results): 308 ms per update"),
    dict(tag="m14", name="No-slip on the elliptic cone", applies="no-slip scenes",
         before="The no-slip pass ran only with the pyramidal friction cone and small models",
         now="New: it also runs with the elliptic cone and models up to 128 joints"),
    dict(tag="m15", name="Faster forward solve with many contacts", applies="P2P-sized models",
         before="Worlds with many contacts fell back to slower memory",
         now="Faster (perf patch, same results): the forward solve is about 10% faster for P2P tool worlds at 1,024 worlds (2.6% slower at 4,096)"),
    dict(tag="m16", name="Up to 511 contacts per world", applies="large models",
         before="At most 255 contacts per world",
         now="New: up to 511"),
    dict(tag="m17", name="Up to 4,095 constraint rows per world", applies="large models",
         before="At most 1,023 constraint rows per world",
         now="New: up to 4,095"),
    dict(tag="m18", name="Smaller backward kernel", applies="opt-in",
         before="The backward kernel's code was too big for the GPU's instruction cache",
         now="Faster (perf patch, same results): P2P training updates 1.8% faster"),
    dict(tag="m19", name="Up to 16 child bodies per body", applies="large models",
         before="At most 8 child bodies per body (P2P's soft stress ball has 12 segments on one core)",
         now="New: up to 16"),
    dict(tag="m20", name="Per-world parameters with the elliptic cone", applies="P2P (elliptic cone)",
         before="Per-world object size, mass and inverse weights refused the elliptic cone, so P2P had to use the "
                "pyramidal cone, which grips with about half the set friction",
         now="New: they run with it (not yet the per-world foot contact fields); P2P steps at 1.05 M/s forward, "
             "0.061 s backward at 2,048 worlds (pyramidal 1.35 M/s, 0.052 s)"),
    dict(tag="m21", name="Friction anchors on twisting contacts", applies="opt-in (DK_ANCHOR)",
         before="Anchors held condim-3 contacts only; torsional friction crept at any torque",
         now="New: condim-4 contacts hold a twist without creep and let go at 1.01-1.04x the torsional limit, as "
             "MuJoCo C with the same anchors; one-step gradient median error 4e-5 to 5e-4"),
    dict(tag="m22", name="Cheaper friction anchors", applies="opt-in (DK_ANCHOR)",
         before="After each substep the anchors re-evaluated every constraint row for the normal forces and scanned the "
                "whole table for each contact",
         now="Faster (perf patch, same results): normal rows only, last substep's slot first; P2P stress ball with "
             "anchors 1.4% faster"),
    dict(tag="m23", name="Load-dependent fingertip twist", applies="opt-in (DK_ANCHOR_SPIN, with DK_ANCHOR)",
         before="A twisting contact had one torsional friction and an anchor spring set by the contact's normal "
                "stiffness, whatever the load",
         now="New: spin spring kappa x the normal force and torsional friction x cbrt(f_n / f0), from the last "
             "substep (a Hertz gel fingertip); Sharpa reference twist within 2.6% at 1.5 to 3 N; off: bitwise as "
             "before; MuJoCo C parity unchanged (138 / 130 of 147, every 4th scene)"),
    dict(tag="m24", name="Soft joints", applies="opt-in (DK_SOFT_JOINT; joint user words k3, eta)",
         before="A soft object's segment joint had a linear spring and a constant frictionloss; a hardening spring "
                "was only possible as an explicit applied force, unstable at P2P's 6.67 ms step",
         now="New: spring k q + k3 q^3, frictionloss bound + eta |spring| from the substep's start, the soft spring "
             "backward Euler at the predicted position (held in the joint's range); toy hinge and slide match "
             "MuJoCo C (emulated) to the bit, one-step gradient median error 2e-4 to 2e-3; P2P 10-capsule toilet "
             "roll passes the squeeze bench at 1.92x / 1.84x the default step; off: generated source identical "
             "(source matrix); MuJoCo C parity unchanged (138 / 130 of 147, every 4th scene)"),
    dict(tag="m25", name="Deformable objects", applies="opt-in (geom numerics dent_modes, dent_law, dent_law_end, "
         "dent_bend, dent_tube)",
         before="A soft object was a chain of capsules on soft joints: a lumpy shape, and the 16-capsule toilet roll "
                "cost 3.2x the step; a cylinder on P2P's box table went through GJK/EPA and its dual-number adjoint",
         now="New: a smooth sphere or hollow cylinder with whole-body shape modes in the contact rows and a force law "
             "F = a x^p per contact (by the partner's radius; end-face laws; a flat partner's law bending over), the "
             "contact's force at rest exact against numpy, VJP 1e-6 to 1e-5 in float64; an exact hollow-cylinder "
             "contact for spheres, capsules and boxes (P2P roll: backward 0.12 -> 0.72 M steps/s, gradient p99 5.7e4 "
             "-> 7.4); P2P squash ball 1.70 / 0.96 M steps/s, toilet roll 1.41 / 0.72 M steps/s (tools 1.37 / 0.64); without the "
             "numerics: unchanged, apart from two fixed margin-build edits; MuJoCo C parity unchanged (138 / 130 of "
             "147, every 4th scene)"),
    dict(tag="m26", name="Fixed contact order", applies="opt-in",
         before="A world's contacts reached the solver in the order the GPU threads found them, which the compiled "
                "collision code decides, so any edit of that code changed results in the last digits",
         now="New: contacts sorted by pair, so the collision code can change or move without changing a bit; P2P "
             "training updates 12% faster with its box contacts batched across worlds; off: unchanged; MuJoCo C "
             "parity unchanged (138 / 130 of 147, every 4th scene)"),
    dict(tag="m27", name="Ring modes for the roll", applies="opt-in (geom numeric dent_modes [2, b] on a dent_tube geom)",
         before="The roll had no whole-body modes, only a law per contact: a squeeze could not widen it, and a plate on "
                "the lying roll met 147 N at 12 mm (the finite-element roll: 87 N). With deferred contact pairs the "
                "split forward's last pre kernel read stale geom poses for the modes' Jacobian columns",
         now="New: the ring's two n = 2 modes along the length (the radial part of the contact's outward normal times "
             "cos 2 theta, sin 2 theta; the bore at 0.86), stiffness fitted to the FE roll between plates: 12 mm widen "
             "it 5.0 mm across (FE 5.1 mm) at 82 N (FE 87 N; redone with the plates pushing along their normal, 55 N "
             "and 4.7 mm, which the refit P2P numerics give as 53 N and 4.5 mm); fingers against numpy exact, VJP median 0 in float64; "
             "P2P roll 1.33 / 0.55 M steps/s, gradient p99 24 / 18 (tools 1.37 / 0.64); the geom poses computed in that kernel for dent builds; without the "
             "numerics: unchanged, so MuJoCo C parity is m26's"),
    dict(tag="m28", name="Elliptic cone with the cylinder job pool", applies="fix (elliptic models with DK_CY_POOL=1)",
         before="The elliptic edit (m20) patches the backward pass's contact rows once; the cylinder job pool's pre pass "
                "repeats two of those lines, so P2P's elliptic build stopped (and a pre pass left on the pyramidal rows "
                "would read other rows than the backward pass)",
         now="Fixed: the pre pass gets the elliptic rows too. P2P elliptic with its default switches against MuJoCo C in "
             "float64: tool position p99 2.5e-9 m, gradients the same as without the cooperative pass (norms equal); "
             "pyramidal P2P bitwise equal to m25; no other build's text changes (0 of 15,836 cases)"),
    dict(tag="m29", name="Double precision: queries and backward options", applies="fix (DK_FP64=1 builds)",
         before="Double-precision builds stopped with a type error in the dynamics queries (mass matrix, Jacobians, "
                "kinematics of multi-tree models) and in the backward pass's soft clamp, contact gradients and "
                "cone_mu / impulse_clip surrogates",
         now="Fix: these run in double precision and match float32 to about 1e-6; float32 builds unchanged (bitwise)"),
    dict(tag="m30", name="Pooled box-box and capsule-box contact adjoint", applies="opt-in (DK_ADJ_GEOM_POOL=1, nv <= 64)",
         before="Compiling box-box and sphere/capsule-box dual passes inside k_adjoint pushed it to 255 registers, "
                "1,632 B stack and 358 KB SASS (above Hopper's 128 KB L1 I-cache, 8 worlds/SM = 1,056 worlds/wave)",
         now="Faster (perf patch, bitwise equal in JAX and PyTorch): lifts those dual passes into standalone pooled "
             "kernels before k_adjoint (181 regs, 368 B stack, 244 KB SASS; ~86 MB pool VRAM per 1,024 worlds at 3 "
             "substeps). P2P training updates 23% faster at 1,024 worlds (0.164 -> 0.126 s/u) and 32% at 2,048 "
             "(0.251 -> 0.170 s/u); bench_diffsim exact grad 1.39 -> 1.55 M/s (1,024) and 1.39 -> 2.07 M/s (4,096) "
             "bitwise on m28 switches, 2.68 / 1.70 M/s (1,024) and 4.22 / 2.59 M/s (4,096) with P2P's full switches; "
             "source matrix 2,050 ok / 90 refused / 0 patch errors; fp64 q4 gradcheck 126/126 available scenes "
             "(110 passed, 0 regressions vs main)"),
    dict(tag="m31", name="Play2Perfect's switches are the default", applies="always on",
         before="Every Play2Perfect setup had to turn on ten switches; without them builds ran the older, slower paths. "
                "With some of them on, heightfield gradients were wrong (contact sorting) and models beyond 64 dofs with "
                "cylinder contacts crashed (DK_CY_POOL=1)",
         now="Command-buffer handlers, hoisted inverse weights, the cylinder job pool, deferred cylinder pairs, sorted "
             "contacts, rolled contact loops, double-precision convex collision and the GH200 hold-backs are on without "
             "a switch, and the older paths are gone (DK_CONTACT_ROLL=1 is refused: unset it). Changes rounding. Fix: "
             "both bugs; also models with per-joint limit solref, which m30 could not build. DK_DEFER_BOX stays opt-in",
         grad="fp64 q4 set, 147 scenes: 0 regressions in the one-step check and the gradient check"),
    dict(tag="m32", name="Faster solver on GH200", applies="always on",
         before="The solver's kernel carried a second copy of itself for worlds too big for the fast memory, even when "
                "every world fits",
         now="Faster (perf patch, same results): P2P's forward + backward takes 8% less time at 1,024 worlds"),
    dict(tag="m33", name="Overlapping kernels on GH200, and a crash fix", applies="always on",
         before="Kernels waited for others whose results they did not need yet, and the G1 without objects crashed on "
                "GH200 (a compiler bug that m32 ran into)",
         now="Fix: no crash. Faster (perf patch, same results): P2P training updates take 6% less time"),
    dict(tag="m34", name="Faster gradients of box, cylinder and mesh contacts", applies="always on",
         before="Threads working on these contacts got their workspace one after the other and then ran almost alone. In "
                "m32 and m33, gradients of cylinder contacts crashed",
         now="Fix: no crash. Faster (perf patch, same results): forward + backward is 2.7× faster with three stacked "
             "boxes"),
    dict(tag="m35", name="Faster gradients of mesh contacts, welds, FetchSlide", applies="always on",
         before="The backward pass worked through mesh contacts one after the other, and every world waited for the one "
                "with the most. Weld constraints were refused. After m34, 64 of the 147 test scenes (hands with coupled "
                "joints that touch cylinders) did not build, and gradients with the elliptic cone and no-slip did not "
                "compile",
         now="Fix: these scenes build again. Faster (perf patch, same results): forward + backward of the two mesh test "
             "scenes is 4.5 to 5.5× faster. New: weld constraints with gradients, and Gymnasium-Robotics' FetchSlide",
         grad="fp64 q4 set, 147 scenes against the run of 22 Dec: gradients 0 regressions; one-step and free-run check: "
              "one long free run (the G1 falling into a crowd of objects) is now just over its limit, with exactly m34's "
              "numbers; with its start nudged by 1e-12, MuJoCo C misses that limit against itself in 2 of 15 tries"),
    dict(tag="m36", name="Rolling friction", applies="models that ask for it (condim 6)",
         before="Contacts could resist sliding and twisting but not rolling, so a ball on a slope never stopped",
         now="New: rolling friction, with both friction cones and with gradients. Play2Perfect training with it on the "
             "object takes 10% longer per update than with torsional friction. Models without it run the same code as "
             "before",
         grad="22 new scenes, all matching MuJoCo C, with gradients that pass the finite-difference check"),
    dict(tag="m37", name="Smooth surfaces", applies="models that ask for them (hands)",
         before="A robot hand's links were built from capsules and rounded boxes, which miss the skin by a few tenths of a "
                "millimetre and tilt the contact direction",
         now="New: one contact shape per link that follows its mesh, for contacts with capsules and boxes. On "
             "a G1 with two hands a step with its gradient takes 12 to 14% longer than with capsules and boxes. "
             "Models without them give the same bits as before",
         grad="MuJoCo has no such shape. Against finite differences of whole steps in float64, 81 to 96% of the worlds agree "
              "within 1% on four robot hands (over 99% with capsules and boxes); where a part is too thin for a clear way "
              "out, the contact's direction is held fixed. The 147 scenes of the fp64 q4 set: every verdict as with m36"),
    dict(tag="m38", name="Two faults of m37", applies="smooth surfaces; tendon limits",
         before="In the default setting, contacts with a smooth surface gave NaN gradients (about 98% of "
                "worlds in trained play with four robot hands). With DK_ADJ_GEOM_POOL=1, as Play2Perfect trains, models with tendon limits did not compile",
         now="Fix: both. The compiler took two numbers of the contact's point for undefined; they are read back explicitly now",
         grad="Four robot hands, 1,024 trained play states each at three moments: every gradient finite, DK_ADJ_GEOM_POOL off and on within 5e-5 of each other"),
    dict(tag="m39", name="Faster training", applies="JAX training with remat, JAX tasks",
         before="When a reward read the contacts, training with rematerialization simulated every step twice, the second time "
                "only to get the contact table back",
         now="Every step is simulated once. The gradient of the tasks' body positions is cheaper too. Training a G1 with two "
             "hands: 1.40 to 1.46× as many samples per second on four hand models (engine of feat/surface-pairs with this "
             "change), with the same results bit for bit; "
             "Play2Perfect with one hand gains 1 to 2%. New: PERFORMANCE.md, how to profile the engine and training",
         grad="The engine's own code is unchanged, so its check against MuJoCo C stands. 706 of 706 logged values of 60 "
              "training updates are equal; the remat check now covers rewards that read contacts"),
    dict(tag="m40", name="Queries in CUDA graphs", applies="dynamics queries, DK_ENVS_CUDA_FK=1",
         before="A training loop that asked the engine for body positions, the mass matrix or Jacobians left the CUDA graph at "
                "every step",
         now="These calls are recorded into the graph too. A G1 with two hands that takes its body positions from the engine "
             "(DK_ENVS_CUDA_FK=1) trains at 366 instead of 385 ms per update on a GH200, with the same results bit for bit",
         grad="Neither the simulation nor its gradient changed, so the check against MuJoCo C stands"),
    dict(tag="m41", name="One wait per grid read", applies="smooth surfaces",
         before="To find the distance to a hand's surface the engine reads 27 neighbouring values of a grid. It waited for memory "
                "after every three",
         now="It asks for all 27 first and waits once. G1 with two exact hands: 2 to 2.5% less time per forward control step on "
             "four hand models, about 1% per training update; Play2Perfect with one hand 0.1 to 0.8%",
         grad="Same results and gradients bit for bit, in float32 and float64. The code of models without smooth surfaces is unchanged"),
    dict(tag="m42", name="Surfaces that touch surfaces, exact gradients", applies="models with smooth surfaces (hands)",
         before="A smooth surface could only touch capsules and boxes, so fingers met each other through simpler stand-in "
                "shapes, and real tools could not be used. Gradients were approximate where a hand part is thin or flat",
         now="New: two surfaces collide, such as two fingers or a finger and a scanned tool, and thin tools lie flat on a "
             "table. The gradients are exact there too. This makes a training step of the engine 4 to 9% longer with exact hands. Models without surfaces run the same code as before",
         grad="MuJoCo C now gets the same contact routine (step 54), so hands are checked like every other scene: 15 scenes "
              "with four robot hands, boxes and scanned tools all pass in float64. One step differs by about 1e-6 (at most 2e-5 "
              "in 99% of states), and 98 to 100% of gradients are within 10% of finite differences, most within 0.01%. All 561 scenes: "
              "535 match forward, 8 more within MuJoCo C's own tolerance, and the gradients of 503 are right; none is worse than on m41. The full run was made before the last "
              "fixes to the search on surfaces, and the 15 hand scenes again after them; the compiled code of the others is the same"),
    dict(tag="m43", name="Faster solves in the backward pass", applies="models with 49 to 64 degrees of freedom",
         before="The backward pass solves two triangular systems per step. On models of this size it went through the matrix one "
                "column at a time",
         now="It takes 8 columns at a time, as smaller models did already. G1 with two exact hands: the backward kernel takes 21% "
             "less time on two hand models and 1% less on two others, up to 1.4% of a training update",
         grad="Same results and gradients bit for bit, in float32 and float64: all 33 scenes of this size were run again and equal "
              "m42's parity runs in every number. Models of other sizes run the same code as before"),    dict(tag="m44", name="Faster contact gradients by default", applies="boxes, capsules and exact hand shapes, up to 128 degrees of freedom",
         before="The gradients of these contacts were computed inside the large backward kernel. A faster way, in kernels of "
                "their own, was there since m30 but off by default, and did nothing on models with more than 64 degrees of freedom",
         now="It is on by default and works up to 128 degrees of freedom. Play2Perfect with one hand and exact shapes, at the "
             "default settings: 269 to 150 ms per training update. On scenes without exact hand shapes the gain is small: the "
             "backward pass takes 13% less time on a G1 with a small box and 3% less on two hands with several objects",
         grad="All 336 parity scenes it reaches were run again in float64. The forward step is the same bit for bit in every one, "
              "the gradients in 333; the other three, with exact hand shapes, differ by at most 2e-14. The verdicts are those of "
              "m42's full run: 325 match forward and 325 gradients are right. Other scenes run the same code as before"),
    dict(tag="m45", name="Soft objects that can be held", applies="opt-in (geom numeric dent_law with DK_ANCHOR)",
         before="A soft force law per contact needed the pyramidal cone and friction anchors need the elliptic one, so a "
                "soft object crept out of any grip. Since m44, soft objects touching boxes did not build at all",
         now="Both work together. A rubber cable in a tight slot: the pull is within 1% of friction times the walls' force, "
             "80% of it is held without creep (0.16 mm/s without anchors), and it buckles within 9% of Euler's load. On a "
             "hand pressing a tool onto the table, with a law, 1,024 worlds: 1.64× the pyramidal cone's time forward and 1.46× with "
             "gradients, nearly all of it the elliptic cone; on a squeezed ball 1.20× and 1.14×",
         grad="One-step gradients right to 2e-5 in float64, and the float32 ones agree with them. The anchors' memory carries "
              "no gradient. Models without a law run the same code as before (14,460 builds compared), so no parity scene was "
              "rerun: the last full run is m42's, with 336 scenes rerun for m44"),
    dict(tag="m45", name="Thousands of exact shapes in one model", applies="smooth surfaces with more than 64 MB of grids",
         before="The grids of all exact shapes were part of the generated source code, so a model could hold a few dozen",
         now="Large sets go to a file beside the compiled library. Play2Perfect trains with 1,200 scanned tools, a different one "
             "in each world",
         grad="All other models run the same code as before: 15,630 builds compared, and all 15 hand scenes with exact shapes in "
              "float64. Two of these scenes with the grids in the file give the same steps and gradients bit for bit"),
]

# Open upgrade directions: (direction, metric key, metric label, status, next step). Metrics come from tracker.json.
OPEN = [
    ("G1 gradient against upstream 1.0.5", "0.92×", "this fork's forward + backward on ∇Mimic's G1 against upstream "
     "1.0.5 (1.35 vs 1.47 M steps/s at 8,192 worlds, 1.19 vs 1.31 at 2,048; GH200, benchmarks/mimic); the "
     "forward is equal (2.55 vs 2.54 M), training updates 2-3% slower, tracking the same", "open",
     "find which merge since 1.0.5 slows the G1's backward (time each tag m0..m29 on bench_g1.py)"),
    ("Per-world armature on big models", "4", "models over 32 bodies whose per-world armature build fails", "open",
     "fix the edit the 33-64 body build misses"),
    ("Contact margins", "4", "margin test scenes the engine refuses (contact tests left without the margin)", "open",
     "m25 fixed two margin edits (plane-box pattern, the convex path's is_discrete count); rerun the 4 scenes"),
    ("Contact surrogate coverage", "4", "scenes where the contact-gradient surrogate fails to build", "open",
     "repair its edit for the mid-phase, large-body and noslip builds"),
    ("Sharpa hand gradients", "197%", "largest gradient error with P2P's Sharpa hands until 26 Dec (170% with one hand "
     "on the arm, 197% with the G1's two hands squeezing a box or ball)", "done",
     "exact servo gradients are now the default (G1: 64 of 64 directions right against 4 of 64)"),
    ("Stiffer contacts in float32", "hand32", "hand scenes that differ from MuJoCo C in float32 (fine in float64)", "open",
     "compute the stiff contacts in double inside the float32 step"),
    ("Long-rollout gradients", "4e8", "median gradient error over 150 steps on two-hand scenes (0.1 over 10 steps), with "
     "the old servo gradients. One hand pressing a tool onto the table, exact servo gradients: 0.0003 over 10 steps, 0.07 over 150", "open",
     "rerun the two-hand scenes with the exact servo gradients"),
    ("Gradient memory, converged collision", "oom", "scenes whose gradient check runs out of GPU memory", "open",
     "rerun them now that m11 moved the workspace"),
    ("Capsules across a box's edge in float32", "4.6%", "of nearly flat placements, in the worst case, lose one of their two "
     "contacts for a step (the collision code run on a CPU; none in float64)", "open",
     "m45 fixes it where the capsule or box has a soft force law; turn the fix on for every model and rerun the parity "
     "scenes with capsules on boxes"),
    ("Gradients while an anchor holds", "0.72", "cosine between the gradient and finite differences over 20 steps of a held "
     "cable with friction anchors, at half the right size (0.9999 without anchors)", "open",
     "carry the anchors' stretch through the backward pass"),
    ("Curved shapes on bumps, gradients", "curved", "terrain scenes with curved shapes failing the gradient check", "parked",
     "a dedicated gradient for curved-shape contacts"),
    ("Float64 differences", "bad64", "scenes that still differ from MuJoCo C in float64", "open",
     "look at object piles with nearly tied contacts"),
    ("Terrain in the default mode", "100%", "of the checked worlds have correct gradients. This mode had not compiled "
     "since 22 Dec 2026, which also stopped NablaPO's terrain training", "done",
     "fixed on 28 Dec 2026; flat ground and the other terrain mode are unchanged"),
    ("Scene size", "256", "collision shapes per scene that terrain builds allow", "open",
     "m12 lifted the limit elsewhere; check scenes of about 400 shapes"),
    ("Small scanned tools on a table", "0.55 mm", "deepest an eraser sinks into the table while it trembles, instead of lying "
     "still (12 to 83°/s); a short screwdriver and a marker rock or roll. 8 of 12 scanned tools lie still (under 4°/s)", "open",
     "give flat faces start points that stay the same from step to step; longer search steps hardly helped"),
    ("Cylinder contacts", "2.7×", "slower backward pass with P2P's cylinder tools than with a cube", "open",
     "measure again: m34 made gradients of cylinder contacts much faster"),
    ("Forward solve speed", "1.25 ms", "P2P's forward + backward per control step at 1,024 worlds on a GH200 (1.58 ms "
     "in m31)", "open",
     "the matrix factorization in the Newton solve, a third of the solver's time"),
    ("Backward kernel size", "264 KB", "of machine code in P2P's backward kernel", "open",
     "move more of the contact and solver code into kernels of their own"),
    ("Backward pass in bigger scenes", "67%", "of the backward kernel's samples wait for its code to load, with 65 "
     "joints and touching boxes", "open",
     "m34 made these scenes up to 2.7× faster; next, split this kernel into smaller ones"),
    ("Contact order", "12%", "faster P2P updates with the hand's box contacts batched across worlds", "open",
     "m26 adds the fixed order (opt-in) and P2P uses it; next, make it the default for every scene"),
    ("Flat plate along a deformable roll", "0.96×", "the roll's plate force at 12 mm (53 N) against the finite-element "
     "roll it is fitted to (55 N); it widens 4.5 mm across (FE 4.7 mm)", "done",
     "m27's ring modes, refitted on 21 Dec: the FE plate test had pushed the end faces near the rims along the roll's "
     "axis, which no plate can do (87 N; pushed along the plate's normal: 55 N); ring stiffness 66 -> 47 kN/m, P2P speed "
     "unchanged; the bench's column-model curve (11 N) is the soft roll's, not the firm one P2P uses"),
    ("Elliptic cone in P2P", "0", "P2P elliptic builds that stop with its default switches (2 copies of a patched line "
     "before m28)", "done",
     "m28 patches the cylinder job pool's copy too; float64 against MuJoCo C: tool position p99 2.5e-9 m (pyramidal "
     "2e-15), elliptic at 4.5 updates/s against pyramidal's 4.9 without the cooperative pass"),
    ("Scenes of 49 to 64 joints", "1.5×", "faster training of a G1 with two hands on a GH200 (474 instead of 718 ms per "
     "update): the solver factors its matrix in blocks of 8 columns", "done",
     "on by default since 26 Dec 2026, bitwise the same results on all 18 parity scenes of this size (steps and "
     "gradients); 1.3× faster steps at 1,024 worlds and 1.6× at 4,096 on a hand with clutter"),
    ("Two robots in one world", "3.0×", "slower per world with two P2P arms than with one (1,024 worlds; 3.6× at 4,096; "
     "it was 4.4× and 5.6×, and 6.2× on 18 Dec). Most of it is solving both arms as one system", "open",
     "that system is factored in blocks since 26 Dec 2026: steps 1.5× faster, 1.4× with gradients; the results change in "
     "the last digits, and ten two-arm scenes match MuJoCo C as before. Solving each hand on its own would not help the "
     "G1, whose object joins the hands in most steps"),
    ("Float32 with two robots", "4 of 21", "two-robot P2P scenes that differ in float32 (all match in float64)", "open",
     "find which contacts between the robots cause it"),
]

# What makes training harder, in particular the gradients more ill-behaved: (what, why, seen, what helps). Kept as
# measured in our runs or in the cited papers; extend when a run shows a new one.
HAZARDS = [
    ("Servos at their force limit", "MuJoCo Warp's gradient rule (clamp_kv 0, our default until 26 Dec 2026) keeps a servo's "
     "damping term in the gradient of a force its forcerange clamps, where the true slope is zero",
     "the G1 with two Sharpa hands squeezing a box or ball (play2perfect tools/g1envcheck.py, float64, 16 states x 4 "
     "directions): a wrist servo at its 5 N m limit in 15 of 16 states, 4 of 64 directions within 1e-3 of central "
     "differences (largest error 197%), the one unsaturated state exact; the forward step matches MuJoCo C to 4e-13 m",
     "the exact mode (clamp_kv 1: 64 of 64, largest error 2e-7); servos with headroom (lighter objects, stronger "
     "wrists)"),
    ("Large dry friction on light dofs", "a frictionloss row near its bound switches between stick and slip; the "
     "exact one-step gradient does not see the switches finite differences cross",
     "P2P soft roll, 8-step window: grasp-state median relative error 0.99 with frictionloss 0.5 N (solimpfriction "
     "0.9999) against 0.12 near zero friction; 0.09-0.14 at solimpfriction 0.99; any active friction also costs "
     "about 20% of the forward (more solver work)",
     "softer friction rows (solimpfriction 0.99-0.999, at the cost of slow creep); keep friction-made hysteresis "
     "small where the bench allows"),
    ("Stiff contacts", "a short solref time constant or solimp near 1 makes the step Jacobian large; products over "
     "the window blow up although each step's gradient is exact",
     "timeconst 0.005 s: 5% of per-sample gradients over 1000× the median, training diverges without clipping, "
     "return 0.92 → 0.77 with it; 0.0025 s: 10-step gradient norm 39 → 1.9e4 (arXiv 2612.14423)",
     "per-sample clipping; timeconst ≥ 0.01 s; shorter or adaptive windows (AHAC); a softer adjoint than forward"),
    ("Cylinders on a box", "a standing cylinder on P2P's box table goes through GJK/EPA, and its adjoint replays the "
     "search over dual numbers: face-on-face contacts whose witness features keep switching",
     "P2P toilet roll, plain MuJoCo cylinder too: free-space gradient p99 1e5-1e6, max 1e11; backward 5x slower",
     "an exact distance field for the pair (m25's tube against a box: p99 7.4, backward 0.72 M steps/s)"),
    ("Light dofs in contact rows with heavy implicit damping", "the contact solve sees the armature only; the "
     "step's implicit damping and spring come after it, so a light dof takes the contact's impulse and the step "
     "then holds it: the body sinks into its support and bounces",
     "P2P squash ball's shape modes at their 1.9 g modal mass: 4 mm into the table and 4 mm up at rest; the "
     "2.4-minute smoke reached a goal in 8.6% of episodes, 27-35% with 0.12 kg",
     "armature at least the body's share of the inverse mass (dent.check: 6 / (4 pi) x the object's mass)"),
    ("Soft contacts the policy can use", "MuJoCo's resting depth is (1−d)/d · F/m · (dτζ)²: a light object pressed "
     "hard sinks, and the policy learns to press it into the table",
     "a 0.1 kg tool sinks 1.9 cm under ~130 N in the P2P runs; dmax 0.99 and τ 13.4 ms cut the worst case to 4 mm",
     "stiffer object contacts (solimp/solref per object geom); a finger-force penalty; check in a rigid simulator"),
    ("Conditioning as contacts harden", "R = (1−d)/d · Â shrinks 5× from d 0.95 to 0.99: in float32 with few solver "
     "iterations the forward is less converged and the implicit adjoint stops matching it",
     "hand scenes off in float32 and fine in float64 (Open directions)",
     "Newton with more iterations, fp64 for stiff rows, or a larger R in the adjoint only"),
    ("Long windows through contact", "the window's Jacobian product grows like ‖∂f/∂x‖^H; through stick–slip and "
     "impacts the dynamics are close to chaotic",
     "two-hand scenes with the old servo gradients: median error 0.1 at 10 steps, 4e8 at 150; one hand pressing a "
     "tool onto the table with the exact ones: 0.0003 and 0.07, and 7e-8 at 150 in float64 with 50 solver iterations; SHAC/Schwarke: > 16 steps explode",
     "32-step windows plus a critic; cut the window at stiff contacts; gradient-norm clipping"),
    ("Contact onset and mode switches", "no force before touching gives no gradient to approach; d0 > 0 or sticking "
     "→ sliding make the force jump", "first-order estimates biased at onset (Suh et al. ICML 2022); on P2P policy "
     "states the exact gradient is right, but where hand contacts start, end or chatter the set of contacts changes "
     "within 0.1 mm in about 70% of directions, so it holds only very close to the state; the engine's cone_mu and "
     "impulse_clip surrogates do not bring that one-step gradient closer to the smoothed one",
     "solimp d0 = 0; forces at a distance in the backward only (DiffMJX CFD); mixing with zeroth-order estimates"),
    ("Solves that run out of iterations", "the gradient is taken at the solver's last iterate; a substep that "
     "stops at its iteration limit before converging is differentiated at a point that is not the solution",
     "about 4% of P2P contact onsets hit the 10-iteration limit; there the gradient moves by a few percent "
     "typically and by up to 170% once the solve converges", "more iterations where contact starts; drop or clip the gradient of capped substeps"),
    ("Near-tied collision features", "when the witness face, edge or vertex of a GJK/EPA or box-box contact is about "
     "to change, the contact point and normal jump, and the replayed derivative is one-sided",
     "curved shapes on bumps fail the gradient check (steps 32–34); f64 differences in piles with near-tied contacts",
     "smooth support functions (capsules, spheres) where the task allows; replay at converged collision"),
    ("Non-unique forces at rest", "several contacts carrying one load: only R picks the split, so as R → 0 the "
     "split and its derivative become ill-conditioned", "a tool lying flat on the table: four box–plane contacts",
     "keep R > 0 (no hard limit d → 1); least-norm choice as in Nimble if R is ever dropped"),
    ("Slow worlds", "not a gradient error but fewer updates per hour: one world with an expensive collision pair sets "
     "the time of a single-wave launch", "P2P tools: k_adjoint 7.2×, k_pre 9× a cube (Open directions)",
     "the collision direction above"),
]


# P2P settings: our Play2Perfect port against the original (play2perfect-timing, timing/oscillation/report: build.py
# writes index.html and results.md), shown as a tab of its two tables only (stage 1 and stage 2): a copy of that page, its ids prefixed with p2p- and its CSS scoped
# to the tab. Its notes and training results are p2p_results.md, linked from the tab.
AUDIT = Path(__file__).with_name("p2p_audit.html")



DIFFSIM = ROOT / "benchmarks" / "diffsim" / "results" / "gh200.json"


def diffsim(w):
    """Performance tab: NablaEngine against other differentiable simulators on one scene (benchmarks/diffsim)."""
    if not DIFFSIM.exists():
        return
    R = json.loads(DIFFSIM.read_text())
    runs = R["runs"]

    def get(sim, mode, n, **kw):
        return next((r for r in runs if r["sim"] == sim and r["mode"] == mode and r["worlds"] == n
                     and "steps_per_s" in r and all(r.get(k) == v for k, v in kw.items())), None)
    rows = [("NablaEngine", "m28 · P2P speed switches · gradient: exact servo adjoint (clamp_kv=1)", {"clamp_kv": 1},
             None),
            ("NablaEngine 1.0.5 (upstream)", "upstream (sailab-ai) · gradient: clamp_kv=1", {"clamp_kv": 1},
             None),
            ("MuJoCo Warp #1535", "open pull request · analytic backward, checkpointed per step",
             {"cone": "pyramidal", "scene": None},
             None),
            ("MuJoCo C (CPU, FD)", "4.2 · 288 Grace cores, float64 · gradient by finite differences", {}, None),
            ("Genesis", "1.7 · gradient with its approximate integrator", {"integrator": "implicitfast"}, None),
            ("MJX", "MuJoCo 4.2 · solver loop as a scan for the gradient", {"matmul_precision": "highest"}, None),
            ("DiffMJX", "MJX fork on MuJoCo 3.3.1 · contacts from distance, fixed step", {"variant": "cfd"}, None)]
    fmt = lambda v: f"{v / 1e6:.2f} M" if v >= 5e5 else f"{v / 1e3:.0f}k" if v >= 1e4 else f"{v / 1e3:.1f}k"
    mx = max(r["steps_per_s"] for r in runs if r.get("worlds") == 1024 and "steps_per_s" in r)
    w('<section class="stack" aria-labelledby="h-diffsim"><h2 id="h-diffsim">Against other differentiable simulators</h2>')
    w('<p class="meta">steps per second · 1,024 worlds · float32 on one GH200 per simulator, MuJoCo C in float64 on '
      'the node\'s CPUs · '
      "Play2Perfect's Sharpa hand and KUKA arm on a tool, 6.67 ms steps, 16-step rollouts · "
      '<code>benchmarks/diffsim</code></p>')
    w('<div class="tkey"><span><i style="background:var(--accent)"></i>forward</span>'
      '<span><i style="background:var(--eng)"></i>forward + backward (gradient through all 16 steps)</span></div>'
      '<div class="tchart">')
    for name, detail, kw, nograd in rows:
        w(f'<div class="tr"><div class="tl"><code>{esc(name.split(" (")[0])}</code><span>{esc(detail)}</span></div><div>')
        for mode, col in (("fwd", "var(--accent)"), ("grad", "var(--eng)")):
            r = get(name, mode, 1024, **{k: v for k, v in kw.items()
                                         if (mode == "fwd" and k != "clamp_kv") or (mode == "grad" and k != "integrator")})
            if r:
                v = r["steps_per_s"]
                w(f'<div class="tb" title="{"forward" if mode == "fwd" else "forward + backward"}: {v:,.0f} steps/s, '
                  + (f'{r["gpu_mem_mb"]:,.0f} MB' if r.get("gpu_mem_mb") else "CPU")
                  + f'"><i style="width:{100 * v / mx:.1f}%;background:{col}">'
                  f'<b>{fmt(v)}</b></i></div>')
            else:
                w(f'<div class="tb"><span style="font-size:12.5px;color:var(--muted);align-self:center">'
                  f'{esc(nograd or "not run")}</span></div>')
        w("</div></div>")
    w("</div>")
    w('<p class="meta">Left out because they could not hold the scene: Newton 1.9 (its penalty contacts let the tool '
      "fall through the table at 8 and 32 substeps), JaxSim 0.10 (the arm and hand as SDF against a ground plane; its "
      "explicit integrator cannot take the wrist servo's damping at 6.67 ms and the states go non-finite) and Rewarped "
      "1.3.3 (warp.sim; its import of the scene goes non-finite even at rest without contacts). MuJoCo Warp's release "
      "(1.18 M steps/s forward) has no adjoint; with pull request #1423 (closed) it runs forward, but under its tape the "
      "step goes non-finite once contacts are on. "
      "DiffMJX's adaptive integrator and its gradient at 4,096 worlds gave no result within 7 minutes a run. Brax's "
      "generalized pipeline refuses the scene's integrator.</p>")
    gc = DIFFSIM.parent / "gradcheck_kv.json"
    if gc.exists():
        G = json.loads(gc.read_text())["sims"]
        part = lambda k, n: (f"{n} median cosine {G[k]['fd_cos_median']:.3f}, relative error "
                             f"{100 * G[k]['fd_rel_err_median']:.1f}%") if k in G and G[k].get("fd_cos_median") else ""
        w('<p class="meta">Gradient check on 16 worlds against central differences of the rollout in MuJoCo C '
          f'(the 12 where they are well defined): {part("nablaengine_kv1", "NablaEngine with clamp_kv=1")}; '
          f'{part("mjw1535", "MuJoCo Warp #1535")}; #1423 no finite gradient. NablaEngine\'s adjoint with '
          'clamp_kv=0 (the default until 26 Dec 2026) is MuJoCo Warp\'s surrogate: it keeps the −kv term of a servo whose force '
          'sits at its limit, '
          f'which the Sharpa\'s servos often do, so it departs by about 10% here ({part("nablaengine", "")[1:]}) at the '
          'same speed (1.38 M against 1.39 M steps/s with gradients at 1,024 worlds, one node) '
          '(<code>benchmarks/diffsim/gradcheck.py</code>).</p>')
    gp = DIFFSIM.parent / "gradcheck_mjwpo.json"
    if gp.exists():
        P = json.loads(gp.read_text())["sims"]
        fw = get("MuJoCo Warp, NablaPO patch", "fwd", 1024, scene=None)
        gr = get("MuJoCo Warp, NablaPO patch", "grad", 1024, scene="p2p_sharpa_iiwa_notendon")
        if fw and gr and "mjwnablapo" in P:
            w('<p class="meta">MuJoCo Warp as ∇PO 0.1.1 trains through it (an older state of pull request #1535 with '
              f'two fixes and ∇PO\'s own patches) runs the scene forward at {fmt(fw["steps_per_s"])} steps/s, but its '
              "backward refuses the scene's one tendon, an inert one on the arm's mounting pad. Without that tendon "
              f'(MuJoCo C\'s derivative is unchanged) its gradient runs at {fmt(gr["steps_per_s"])} steps/s and is '
              f'{100 * P["mjwnablapo"]["fd_rel_err_median"]:.0f}% off MuJoCo C (median cosine '
              f'{P["mjwnablapo"]["fd_cos_median"]:.3f}, mostly at the wrist servo), where the head of #1535 is '
              f'{100 * P["mjw1535head"]["fd_rel_err_median"]:.1f}% off; so it is not in the chart.</p>')
    w('<details class="older"><summary>Every run: both world counts, time to the first result, GPU memory</summary>'
      '<div class="scroll"><table><thead><tr><th>Simulator</th><th>Mode</th><th>Worlds</th><th>Steps/s</th>'
      "<th>First result</th><th>GPU memory</th><th>Note</th></tr></thead><tbody>")
    for r in runs:
        note = r.get("error") or ", ".join(str(r[k]) for k in ("integrator", "matmul_precision", "variant") if r.get(k))
        if r.get("clamp_kv") is not None:
            note = f'clamp_kv={r["clamp_kv"]}' + (f"; {note}" if note else "")
        if r.get("cone") == "elliptic":
            note = "elliptic cone (side note)" + (f"; {note}" if note else "")
        if r.get("scene"):
            note = "scene without its pad tendon" + (f"; {note}" if note else "")
        if (r.get("switches") or {}).get("MJW_CLAMP_KV_FIX") == "1":
            note = "servo switch on" + (f"; {note}" if note else "")
        if r.get("procs"):
            note = f'{r["procs"]} CPU processes, {r.get("precision", "")}'
        if r.get("sphere_points"):
            note = f'{r["sphere_points"]} points per sphere; {note}'
        if len(note) > 140:
            note = note[:137] + "…"
        if r.get("finite") is False:
            note = "non-finite states" + (f"; {note}" if note else "")
        sps = f'{r["steps_per_s"]:,.0f}' if "steps_per_s" in r else "–"
        fr = f'{r["first_result_s"]:.1f} s' if "first_result_s" in r else "–"
        mem = f'{r["gpu_mem_mb"] / 1024:.1f} GB' if r.get("gpu_mem_mb") else "–"
        w(f"<tr><td>{esc(r['sim'])}</td><td>{'forward' if r['mode'] == 'fwd' else 'gradient'}</td>"
          f"<td>{r['worlds']:,}</td><td>{sps}</td><td>{fr}</td><td>{mem}</td><td>{esc(note)}</td></tr>")
    w("</tbody></table></div></details></section>")


MIMIC = ROOT / "benchmarks" / "mimic" / "results" / "gh200.json"


def mimic(w):
    """Performance tab: ∇Mimic (∇PO 0.1.1) trained on upstream NablaEngine 1.0.5 and on this fork (benchmarks/mimic)."""
    if not MIMIC.exists():
        return
    R = json.loads(MIMIC.read_text())
    A, B = R["arms"], R.get("bench", [])
    target = {"lafan1": "0.866", "bones": "0.95"}
    w('<section class="stack" aria-labelledby="h-mimic"><h2 id="h-mimic">∇Mimic training on upstream 1.0.5 and on this '
      'fork</h2>')
    w(f'<p class="meta">∇PO 0.1.1 with its own LAFAN1 and BONES-SEED configs, seed 0 · one GH200 per run · '
      f'{esc(R["budget"])} of training · evaluation in MuJoCo Warp, the same for both · '
      '<code>benchmarks/mimic</code></p>')
    w('<div class="scroll"><table><thead><tr><th>Motions</th><th>Engine</th><th>Seconds per update</th><th>Updates</th>'
      '<th>Return at end</th><th>Failed clips</th><th>Target return reached</th></tr></thead><tbody>')
    for k in ("up_lafan1", "fork_lafan1", "up_bones", "fork_bones"):
        if k not in A:
            continue
        a, (e, d) = A[k], k.split("_", 1)
        f, t = a.get("final") or {}, target[d]
        lv = (a.get("to_level") or {}).get(t)
        to = f"{t} at update {lv[0]:,} ({lv[1] / 60:.1f} min)" if lv else f"{t} not reached"
        w(f'<tr><td>{"LAFAN1" if d == "lafan1" else "BONES-SEED"}</td>'
          f'<td>{"upstream" if e == "up" else "this fork"} {esc(a["engine"].get("sha") or "")[:7]}</td>'
          f'<td>{a["s_per_update"]:.3f}</td><td>{a["updates"]:,}</td><td>{f.get("ret", 0):.3f}</td>'
          f'<td>{f.get("failed", "–")} of {R["clips"][d]:,}</td><td>{esc(to)}</td></tr>')
    w("</tbody></table></div>")
    if B:
        g = {(b["label"], b["mode"], b["worlds"]): b["steps_per_s"] for b in B}
        nw = max(b["worlds"] for b in B)
        w(f'<p class="meta">Engine alone on ∇PO\'s G1, 32 control steps from LAFAN1 states, {nw:,} worlds: forward '
          f'{g[("up", "fwd", nw)] / 1e6:.2f} M steps/s upstream and {g[("fork", "fwd", nw)] / 1e6:.2f} M on this fork; '
          f'with the gradient {g[("up", "grad", nw)] / 1e6:.2f} M and {g[("fork", "grad", nw)] / 1e6:.2f} M. The LAFAN1 '
          'runs cross 0.866 between updates 1,000 and 1,500 on both engines (evaluations every 500 updates); the '
          'upstream BONES-SEED run lost about two minutes to host-side stalls between updates.</p>')
    w("</section>")


def scope_css(css, root="#tab-p2p"):
    """The audit page's CSS with every rule limited to the tab (:root and body: the tab itself; main: its column)."""
    out, i = [], 0
    while i < len(css):
        j = css.find("{", i)
        if j < 0:
            break
        sel = css[i:j].strip()
        if sel.startswith("@media"):
            depth, k = 1, j + 1
            while depth:
                depth += {"{": 1, "}": -1}.get(css[k], 0)
                k += 1
            out.append(sel + "{" + scope_css(css[j + 1:k - 1], root) + "}")
            i = k
            continue
        k = css.find("}", j)
        def one(x):
            x = x.strip()
            if x in (":root", "body", "html"):
                return root
            if x == "main" or x.startswith("main "):
                return root + " .p2pa" + x[4:]
            return root + " " + x
        out.append(",".join(one(x) for x in sel.split(",")) + css[j:k + 1])
        i = k + 1
    return "".join(out)


def p2p_audit(w):
    """The audit as the tab tab-p2p; returns the CSS it needs ("" without the copy)."""
    if not AUDIT.exists():
        return ""
    page = AUDIT.read_text()
    css = re.sub(r"/\*.*?\*/", "", page[page.index("<style>") + 7:page.index("</style>")], flags=re.S)
    body = page[page.index("<main>") + 6:page.index("</main>")]
    # only the two tables, stage 1 (play) and stage 2 (assembly): never the rounds or notes, even from a full-page copy
    end = "</table>\n</div>"
    i = body.index('<h2 id="summary">')
    j = body.index(end, body.index('<h2 id="stage2">')) if '<h2 id="stage2">' in body else body.index(end, i)
    body = body[i:j + len(end)]
    assert 'id="round' not in body, "P2P tab: rounds in the tables' range"
    ids = set(re.findall(r' id="([^"]+)"', body))
    body = re.sub(r' id="([^"]+)"', lambda m: f' id="p2p-{m.group(1)}"', body)
    body = re.sub(r'href="#([^"]+)"', lambda m: f'href="#p2p-{m.group(1)}"' if m.group(1) in ids else m.group(0), body)
    w('<div class="panel" id="tab-p2p" role="tabpanel" aria-labelledby="t-p2p" hidden><div class="p2pa">' + body + "</div></div>")
    return (scope_css(css) + "#tab-p2p{background:transparent;font-size:16px}#tab-p2p .p2pa{max-width:none;padding:0}"
            "#tab-p2p .wide{max-width:none;margin-left:0;transform:none;width:auto}"
            "#tab-p2p h1,#tab-p2p h2,#tab-p2p h3{font-family:inherit}#tab-p2p h1{margin-top:0}"
            "#tab-p2p th,#tab-p2p td{white-space:normal;min-width:0}#tab-p2p td.n,#tab-p2p th.n{white-space:nowrap}"
            "#tab-p2p thead th{border-bottom:1px solid var(--rule)}")


def hazards(w):
    w('<section class="stack" aria-labelledby="h-hz"><h2 id="h-hz">What makes training harder</h2>'
      '<p class="meta">Things that make the gradients ill-behaved or training slower, as seen in our runs or in the '
      "cited papers.</p>"
      '<div class="scroll"><table class="ops hz"><thead><tr><th>What</th><th>Why</th><th>Seen</th><th>What helps</th>'
      "</tr></thead><tbody>")
    for t, why, seen, helps in HAZARDS:
        w(f'<tr><td><b>{esc(t)}</b></td><td class="cap">{esc(why)}</td><td class="cap">{esc(seen)}</td>'
          f'<td class="cap">{esc(helps)}</td></tr>')
    w("</tbody></table></div></section>")


def open_dirs(w, T):
    R = T["rows"]
    hands = {s for g in T["groups"] if g["key"] == "hands" for s in g["steps"]}
    m = {
        "hand32": sum(1 for r in R if r["step"] in hands and not r.get("f64only") and kind(r.get("verdict")) == "bad"
                      and kind(r.get("dverdict")) != "bad"),
        "curved": sum(1 for r in R if r["step"] in (32, 33, 34) and r.get("dgrad") is False),
        "bad64": sum(1 for r in R if kind(r.get("dverdict")) == "bad"),
        "oom": sum(1 for r in R if r["step"] in (36, 38) and "binoculars" in r["scene"]),
    }
    bad = ", ".join(r["scene"] for r in R if kind(r.get("dverdict")) == "bad")
    w('<section class="stack" aria-labelledby="h-open"><h2 id="h-open">Open directions</h2>'
      '<div class="scroll"><table class="ops"><thead><tr><th>Direction</th><th>Now</th><th></th><th>Status</th>'
      "<th>Next</th></tr></thead><tbody>")
    for t, key, lab, st, nxt in OPEN:
        v = m.get(key, key)
        tip = f' title="{esc(bad)}"' if key == "bad64" else ""
        w(f'<tr><td><b>{esc(t)}</b></td><td class="big"{tip}>{esc(str(v))}</td><td class="cap">{esc(lab)}</td>'
          f'<td><span class="pill {"v-differs" if st == "open" else "v-na"}">{esc(st)}</span></td>'
          f'<td class="cap">{esc(nxt)}</td></tr>')
    w("</tbody></table></div></section>")


def merged_on(tag):
    """The day a merge tag (or a range such as m4–m6) went into main."""
    ds = [datetime.fromtimestamp(int(git("log", "-1", "--format=%ct", t))) for t in tag.split("–")]
    a, b = ds[0].strftime("%-d %b %Y"), ds[-1].strftime("%-d %b %Y")
    return a if a == b else f"{ds[0]:%-d}–{b}" if ds[0].month == ds[-1].month else f"{a} – {b}"


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()


@functools.lru_cache(None)
def tree(ref):
    """The id of the ref's engine source, as far as parity runs and benches see it: src/ without the ray sensors (no
    scene builds them) and without the version line (a release bumps it after the runs)."""
    try:
        files = git("ls-tree", "-r", ref, "src/").splitlines()
    except subprocess.CalledProcessError:
        return None
    init = "src/nablaengine/__init__.py"
    lines = [x for x in files if x.split("\t")[1] != init and "\tsrc/nablaengine/sensors/" not in x]
    if any(x.endswith("\t" + init) for x in files):
        lines += [x for x in git("show", f"{ref}:{init}").splitlines() if not x.startswith("__version__")]
    return hashlib.sha1("\n".join(lines).encode()).hexdigest()


def load():
    """{src tree: {(fp64, worlds, subset, mode): summary}}; runs of one source join step by step, newer parity wins."""
    runs, bench, chain = defaultdict(dict), {}, []
    for f in sorted(RES.glob("*.json")):
        j = json.loads(f.read_text())
        if f.name.startswith("bench-"):
            ref = f.stem.split("-", 1)[1]
            bench[tree(ref) or f.stem] = dict(j, ref=ref)
        elif re.fullmatch(r"[0-9a-f]{12}-fp\d-w\d+(-q\d+)?-(validate|gradcheck)\.json", f.name):
            chain.append(j)

    def when(j):
        try:
            return int(git("log", "-1", "--format=%ct", j.get("parity") or j["engine"]))
        except subprocess.CalledProcessError:
            return 0
    for j in sorted(chain, key=when):
        t = tree(j["engine"]) or j["engine"]
        k = (j["fp64"], j["worlds"], j.get("subset", 1), j["mode"])
        if k in runs[t]:
            j = dict(j, steps={**runs[t][k]["steps"], **j["steps"]})
        runs[t][k] = j
    return runs, bench


def kind(v):
    v = (v or "").lower()
    return "ok" if v in ("matches", "pass") else "tol" if "toler" in v else "bad" if v in ("differs", "fail") else "na"


def bar(counts, total):
    """Stacked bar (match, within tolerance, differ, no result) and its counts."""
    parts = [("ok", "var(--ok)"), ("tol", "var(--tol)"), ("bad", "var(--bad)"), ("na", "#cfd4da")]
    t = max(total, 1)
    lab = ", ".join(f"{counts.get(k, 0)} {n}" for k, n in
                    (("ok", "pass"), ("tol", "within tolerance"), ("bad", "fail"), ("na", "no result")))
    b = "".join(f'<i style="width:{100 * counts.get(k, 0) / t:.2f}%;background:{c}"></i>' for k, c in parts)
    ks = "".join(f'<span class="k {k}">{counts[k]}</span>' for k, _ in parts if counts.get(k))
    return f'<span class="bar" role="img" aria-label="{lab}">{b}</span><span class="ks">{ks}</span>'


def main():
    runs, bench = load()
    key = {"validate": (True, 16, 1, "validate"), "gradcheck": (True, 16, 1, "gradcheck")}
    labels = {}
    for tg in git("tag", "--list", "m[0-9]*").split():
        labels.setdefault(tree(tg), tg)
    hist = git("rev-list", "--first-parent", "-n", "200", "main").split()

    def label(t):
        return labels.get(t) or "main"

    # per step: the newest run on main's history, per mode
    per = {}   # step -> mode -> (step summary, engine label)
    for c in hist:
        t = tree(c)
        for mode, k in key.items():
            r = runs.get(t, {}).get(k)
            if not r:
                continue
            for s, v in r["steps"].items():   # newest first; a scene the newer run has not finished keeps the older row
                cur = per.setdefault(int(s), {}).get(mode)
                if cur is None:
                    per[int(s)][mode] = (v, label(t))
                    continue
                have = {x["scene"] for x in cur[0]["rows"] if x["done"]}
                fill = {x["scene"]: x for x in v["rows"] if x["done"] and x["scene"] not in have}
                if fill:
                    rows = [fill.get(x["scene"], x) if not x["done"] else x for x in cur[0]["rows"]]
                    rows += [x for n2, x in fill.items() if n2 not in {y["scene"] for y in rows}]
                    per[int(s)][mode] = (dict(cur[0], rows=rows), cur[1])
    steps = sorted(per)
    tot = defaultdict(int)
    for s in steps:
        v, vt = per[s].get("validate", (None, ""))
        g, gt = per[s].get("gradcheck", (None, ""))
        vc = defaultdict(int)
        if v:
            for r in v["rows"]:
                vc[kind(r.get("verdict")) if r["done"] else "na"] += 1
        gc = defaultdict(int)
        if g:
            for r in g["rows"]:
                gc[("ok" if r["passed"] else "bad") if r["done"] and not r.get("error") else "na"] += 1
        n = max(v["scenes"] if v else 0, g["scenes"] if g else 0)
        for k2 in ("ok", "tol", "bad", "na"):
            tot["v" + k2] += vc[k2]
            tot["g" + k2] += gc[k2]
        tot["n"] += n
    gn = tot["gok"] + tot["gbad"] + tot["gna"]

    # speed
    sp = []   # every bench run (the table); the bars and the tile use only the newest engine benched
    bt = {t: int(git("log", "-1", "--format=%ct", j["ref"])) for t, j in bench.items()}
    bnew = max(bt, key=bt.get) if bt else None
    for t, j in bench.items():
        for r in j["scenes"]:
            w4, mj = r.get("worlds", {}).get("4096"), r.get("mujoco_c_ms_per_step")
            if w4 and mj:
                sp.append(dict(r, x=4096 * mj / w4["ms_per_step"], gpu=j.get("gpu", ""), eng=label(t), new=t == bnew))
    x64 = [r["x"] for r in sp if r.get("fp64") and r["new"]]

    out = []
    w = out.append
    now = datetime.now(ZoneInfo("Europe/Zurich")).strftime("%-d %b %Y, %H:%M %Z")
    T = json.loads((HERE / "tracker.json").read_text())
    w('<!--HEADER-->')
    tags = sorted(set(labels.values()) - {"main"}, key=lambda x: int(x[1:]))
    merged = git("describe", "--tags", "--match", "m[0-9]*", "--abbrev=0", "main")   # the newest merge tag on main

    def span(st):
        st = sorted(int(x) for x in st)
        out, a = [], st[0]
        for i, x in enumerate(st):
            if i + 1 == len(st) or st[i + 1] != x + 1:
                out.append(f"{a}" if a == x else f"{a}–{x}")
                if i + 1 < len(st):
                    a = st[i + 1]
        return ", ".join(out)
    vt = next((tg for tg in reversed(tags) if runs.get(tree(tg))), None)
    vdesc = ""
    if vt:
        rv = runs[tree(vt)]   # in full = both checks on every scene of the step; else the quarter sample
        def whole(k):   # steps whose every scene has a result in this full (subset 1) run
            return {st for st, v in rv[k]["steps"].items() if v.get("done") == v.get("scenes")} if k in rv else set()
        full = whole((True, 16, 1, "validate")) & whole((True, 16, 1, "gradcheck"))
        quarter = {s2 for k, r in rv.items() if k[2] > 1 for s2 in r["steps"]} - full
        unfinished = {s2 for k, r in rv.items() if k[2] == 1 for s2 in r["steps"]} - full
        vdesc = "; ".join(x for x in (f"steps {span(full)} in full" if full else "",
                                      f"steps {span(unfinished)} unfinished" if unfinished else "",
                                      f"a quarter of steps {span(quarter - unfinished)}" if quarter - unfinished else "") if x)
    tiles = [(merged, "merged on main (" + esc(git("rev-parse", "--short", merged)) + ")"),
             (vt or "–", "last validated" + (f": {vdesc}" if vdesc else "")),
             (f"{tot['vok'] + tot['vtol']}/{tot['n']}", "match MuJoCo C or within its tolerance"),
             (f"{tot['gok']}/{gn}", "pass the gradient check"),
             (str(len(steps)), "steps of scenes"),
             (f"{statistics.median(x64):.0f}x" if x64 else "–", "median speed vs one MuJoCo C core, 4,096 worlds")]
    out[out.index('<!--HEADER-->')] = (
        '<header class="stack"><div class="top"><h1><span class="logo">' + ICON + '</span>Extended NablaEngine</h1>'
        f'<span class="updated">updated {esc(now)}</span></div><div class="tiles">'
        + "".join(f'<div class="tile"><b>{esc(a)}</b><span>{esc(b)}</span></div>' for a, b in tiles) + "</div></header>")

    w('<div class="tabbox"><nav class="tabs" role="tablist" aria-label="Sections">'
      '<button role="tab" id="t-val" aria-controls="tab-val" aria-selected="true">Validation</button>'
      '<button role="tab" id="t-perf" aria-controls="tab-perf" aria-selected="false" tabindex="-1">Performance</button>'
      '<button role="tab" id="t-upd" aria-controls="tab-upd" aria-selected="false" tabindex="-1">Updates</button>'
      + ('<button role="tab" id="t-p2p" aria-controls="tab-p2p" aria-selected="false" tabindex="-1">P2P settings</button>'
         if AUDIT.exists() else "") + '</nav>')
    w('<div class="panel stack" id="tab-val" role="tabpanel" aria-labelledby="t-val">')
    find = []
    tracker_section(w, T, per, find.append)
    p2p_checks(w)
    history(w, T)

    w("</div>")
    w('<div class="panel stack" id="tab-perf" role="tabpanel" aria-labelledby="t-perf" hidden>')
    if sp:
        mx = max(r["x"] for r in sp if r["new"])
        w('<section class="stack" aria-labelledby="h-speed"><h2 id="h-speed">Speed</h2>')
        bd = datetime.fromtimestamp(bt[bnew]).strftime("%-d %b %Y")
        w(f'<p class="meta">× one MuJoCo C core · 4,096 worlds · one GH200 · full control step · engine '
          f'{esc(label(bnew))} ({esc(bd)}); the merges since then are not benched here</p>')
        w('<div class="tkey"><span><i style="background:var(--accent)"></i>float64</span>'
          '<span><i style="background:var(--eng)"></i>float32</span></div><div class="tchart">')
        by = defaultdict(dict)
        for r in sp:
            if r["new"]:
                by[r["scene"]][bool(r.get("fp64"))] = r
        for sc, d in sorted(by.items(), key=lambda kv: -max(r["x"] for r in kv[1].values())):
            any_r = next(iter(d.values()))
            w(f'<div class="tr"><div class="tl"><code>{esc(sc)}</code><span>{any_r.get("nv", "")} dofs, '
              f'{any_r.get("pairs", "")} pairs, MuJoCo C {any_r.get("mujoco_c_ms_per_step", "")} ms per step</span></div><div>')
            for fp, col in ((True, "var(--accent)"), (False, "var(--eng)")):
                if fp in d:
                    r = d[fp]
                    w(f'<div class="tb" title="{"float64" if fp else "float32"}: {r["x"]:.0f}x, '
                      f'{r["worlds"]["4096"]["ms_per_step"]:.1f} ms per step for 4,096 worlds">'
                      f'<i style="width:{100 * r["x"] / mx:.1f}%;background:{col}"><b>{r["x"]:.0f}x</b></i></div>')
            w("</div></div>")
        w("</div>")
        w('<details class="older"><summary>Milliseconds per control step, every world count</summary><div class="scroll">'
          "<table><thead><tr><th>Scene</th><th>Precision</th><th>256 worlds</th><th>1,024</th><th>4,096</th>"
          "<th>MuJoCo C, 1 world</th><th>Engine</th></tr></thead><tbody>")
        for r in sorted(sp, key=lambda r: (r["scene"], not r.get("fp64"))):
            wv = r["worlds"]
            ms = lambda n: f'{wv[n]["ms_per_step"]:.2f}' if n in wv else "–"
            w(f"<tr><td><code>{esc(r['scene'])}</code></td><td>{'float64' if r.get('fp64') else 'float32'}</td>"
              f"<td>{ms('256')}</td><td>{ms('1024')}</td><td>{ms('4096')}</td><td>{r.get('mujoco_c_ms_per_step', '–')}</td>"
              f"<td>{esc(r['eng'])}, {esc(r['gpu'])}</td></tr>")
        w("</tbody></table></div></details></section>")
    diffsim(w)
    mimic(w)

    w("</div>")
    w('<div class="panel stack" id="tab-upd" role="tabpanel" aria-labelledby="t-upd" hidden>')
    w('<section class="stack" aria-labelledby="h-chg"><h2 id="h-chg">Engine updates on main</h2>')
    w(f'<p class="meta">on top of sailab-ai/NablaEngine · newest first · each merged alone after a parity check '
      f'(tags m1–{esc(merged)}; m0 is what went upstream as PRs)</p><div class="upd">')
    for c in reversed(CHANGES):
        parts = [(k, c[f]) for k, f in (("Before", "before"), ("Now", "now"), ("Gradients", "grad"), ("Note", "note"))
                 if c.get(f)]
        w(f'<article><h3><span class="tag">{esc(c["tag"])}</span>{esc(c["name"])}</h3>'
          f'<p class="cap">merged {esc(merged_on(c["tag"]))} · applies to: {esc(c["applies"])}'
          + (f' · upstream {esc(c["up"])}' if c.get("up") else "")
          + "</p><ul>" + "".join(f"<li><b>{k}:</b> {esc(v)}.</li>" for k, v in parts) + "</ul></article>")
    w("</div></section>")
    open_dirs(w, T)
    hazards(w)
    w("</div>")
    audit_css = p2p_audit(w)
    w("</div>")
    out.extend(find)

    js = """
function $$(q){return Array.prototype.slice.call(document.querySelectorAll(q));}
function setCat(k,o){$$('tr.cat[data-cat="'+k+'"]').forEach(function(r){r.setAttribute('aria-expanded',o);});
  $$('tr.cards[data-cat="'+k+'"]').forEach(function(r){r.hidden=!o;});}
function setStep(s,o){$$('tr.step[data-step="'+s+'"]').forEach(function(r){r.setAttribute('aria-expanded',o);});
  $$('tr.cat[data-of="'+s+'"]').forEach(function(r){r.hidden=!o;if(!o)setCat(r.dataset.cat,false);});}
function setGrp(g,o){$$('tr.grp[data-g="'+g+'"]').forEach(function(r){r.setAttribute('aria-expanded',o);});
  $$('tr.step[data-g="'+g+'"]').forEach(function(r){r.hidden=!o;if(!o)setStep(r.dataset.step,false);});}
function showCat(k){var c=document.querySelector('tr.cat[data-cat="'+k+'"]');if(!c)return;tab('tab-val');
  var st=document.querySelector('tr.step[data-step="'+c.dataset.of+'"]');setGrp(st.dataset.g,true);setStep(c.dataset.of,true);setCat(k,true);}
function tab(id){$$('[role=tab]').forEach(function(t){var on=t.getAttribute('aria-controls')===id;
  t.setAttribute('aria-selected',on);t.tabIndex=on?0:-1;document.getElementById(t.getAttribute('aria-controls')).hidden=!on;});}
$$('[role=tab]').forEach(function(t,i,all){t.addEventListener('click',function(){tab(t.getAttribute('aria-controls'));
  history.replaceState(null,'',t.id==='t-val'?location.pathname:'#'+t.id.slice(2).replace('upd','updates').replace('perf','performance'));});
  t.addEventListener('keydown',function(e){var d=e.key==='ArrowRight'?1:e.key==='ArrowLeft'?-1:0;if(!d)return;
    var n=all[(i+d+all.length)%all.length];n.focus();n.click();});});
function go(el){if(el){var p=el.closest('[role=tabpanel]');if(p)tab(p.id);el.scrollIntoView({block:'start',behavior:'instant'});}}
function key(el,f){el.addEventListener('click',f);el.addEventListener('keydown',function(e){
  if(e.key==='Enter'||e.key===' '){e.preventDefault();f();}});}
$$('tr.grp').forEach(function(r){key(r,function(){setGrp(r.dataset.g,r.getAttribute('aria-expanded')!=='true');});});
$$('tr.step').forEach(function(r){key(r,function(){setStep(r.dataset.step,r.getAttribute('aria-expanded')!=='true');});});
$$('tr.cat').forEach(function(r){key(r,function(){setCat(r.dataset.cat,r.getAttribute('aria-expanded')!=='true');});});
function hash(){var h=location.hash.slice(1);if(h==='updates'||h==='performance'||h==='p2p'){tab(h==='updates'?'tab-upd':h==='p2p'?'tab-p2p':'tab-perf');return;}if(!h)return;
  var el=document.getElementById(h);if(!el)return;
  if(el.classList.contains('step')){setGrp(el.dataset.g,true);setStep(el.dataset.step,true);}
  else if(el.classList.contains('cat'))showCat(el.dataset.cat);
  else if(el.classList.contains('card'))showCat(el.closest('tr.cards').dataset.cat);
  go(el);}
hash();window.addEventListener('hashchange',hash);
var io=new IntersectionObserver(function(es){es.forEach(function(e){if(e.isIntersecting){var v=e.target;
  if(!v.src){v.src=v.dataset.src;v.preload='metadata';}io.unobserve(v);}});},{rootMargin:'300px'});
$$('video[data-src]').forEach(function(v){io.observe(v);});
$$('.card .tab').forEach(function(b){b.addEventListener('click',function(){
  var c=b.closest('.card'),v=c.querySelector('video');v.src=b.dataset.src;v.play();
  c.querySelectorAll('.tab').forEach(function(x){x.setAttribute('aria-pressed',x===b);});});});
var rows=$$('#fbody tr'),cnt=document.getElementById('count');
function val(id){return document.getElementById(id).value;}
var PER=25,page=0,hits=[],pager=document.getElementById('pager');
function show(){var np=Math.max(1,Math.ceil(hits.length/PER));page=Math.min(Math.max(page,0),np-1);
  var a=page*PER,b=Math.min(a+PER,hits.length);rows.forEach(function(r){r.hidden=true;});
  for(var i=a;i<b;i++)hits[i].hidden=false;
  var h='<button data-p="'+(page-1)+'"'+(page?'':' disabled')+'>‹ previous</button>';
  for(var p=0;p<np;p++)h+='<button data-p="'+p+'"'+(p===page?' aria-current="page"':'')+'>'+(p+1)+'</button>';
  h+='<button data-p="'+(page+1)+'"'+(page<np-1?'':' disabled')+'>next ›</button><span>'+(hits.length?(a+1)+'–'+b+' of '+hits.length:'')+'</span>';
  pager.innerHTML=h;pager.hidden=np<2;}
pager.addEventListener('click',function(e){var t=e.target.closest('button');if(!t||t.disabled)return;page=+t.dataset.p;show();});
function filt(){var q=(document.getElementById('q').value||'').toLowerCase(),g=val('fg'),a=val('f64'),b=val('f32'),
  gr=val('fgr'),h=val('fh'),nt=document.getElementById('fn').checked;
  hits=rows.filter(function(r){var d=r.dataset;return (!g||d.g===g)&&(!a||d.f64===a)&&(!b||d.f32===b)&&(!gr||d.gr===gr)
    &&(!h||+d.hard*100>=+h)&&(!nt||d.note==='1')&&(!q||d.txt.indexOf(q)>=0);});
  cnt.textContent=hits.length+' of '+rows.length+' scenes';page=0;show();}
['fg','f64','f32','fgr','fh','fn','q'].forEach(function(i){var e=document.getElementById(i);
  e.addEventListener(i==='q'?'input':'change',filt);});
var dir={};
$$('table.find th[data-k]').forEach(function(th,ci){th.style.cursor='pointer';th.addEventListener('click',function(){
  var k=th.dataset.k;dir[k]=-(dir[k]||(k==='hard'?1:-1));var tb=document.getElementById('fbody');
  rows.sort(function(x,y){var u,v;if(k==='hard'){u=+x.dataset.hard;v=+y.dataset.hard;}
    else if(k==='step'){u=+x.dataset.step;v=+y.dataset.step;}else if(k==='name'){u=x.dataset.sc;v=y.dataset.sc;}
    else{u=x.children[ci].dataset.v||9;v=y.children[ci].dataset.v||9;}
    return (u<v?-1:u>v?1:0)*dir[k];});rows.forEach(function(r){tb.appendChild(r);});filt();});});
rows.forEach(function(r){r.style.cursor='pointer';r.addEventListener('click',function(){
  showCat(r.dataset.cat);go(document.getElementById('sc-'+r.dataset.sc));});});
filt();
"""
    site = HERE / "site"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(
        "<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,"
        "initial-scale=1'><title>NablaEngine status</title><link rel='icon' type='image/svg+xml' href='data:image/svg+xml,"
        + ICON.replace('"', "'").replace("#", "%23").replace("<", "%3C").replace(">", "%3E") + "'>"
        '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">'
        f"<style>{CSS}{audit_css}</style></head><body><main>{''.join(out)}</main><script>{js}</script></body></html>")
    print(f"wrote {site / 'index.html'}")
    # shields.io endpoint badges for the README (https://shields.io/badges/endpoint-badge), published beside index.html
    match, share = tot["vok"] + tot["vtol"], (tot["vok"] + tot["vtol"]) / tot["n"] if tot["n"] else 0
    (site / "badges").mkdir(exist_ok=True)
    for name, label, msg, color in (
            ("engine", "engine", merged, "blue"),
            ("validation", "validation", f"{match}/{tot['n']} match",
             "brightgreen" if share >= 0.95 else "green" if share >= 0.85 else "yellow")):
        (site / "badges" / f"{name}.json").write_text(
            json.dumps({"schemaVersion": 1, "label": label, "message": msg, "color": color}) + "\n")


# Before this repo: the nabla session's 212-scene validation set (12-13 Dec), as published in sailab-ai/NablaMimic #2, #3
EARLY = [("1.0.5, Warp contact search, f32", 145, 148),
         ("+ MuJoCo C contacts (#7, #8), f32", 166, 156),
         ("+ float64 (#9)", 208, 192)]
# The engine change each group of steps needed
NEEDS = {"basic": "primitive + convex contacts, float64",
         "hands": "EPA, mesh hill climb",
         "clutter": "objects per world, global-memory fallback",
         "artic": "plane vs box",
         "hf": "heightfields, smooth-pair gradient, warp sync, >2,048 pairs"}


def num(x, mm=False):
    if x is None:
        return "–"
    if mm:
        return f"{x:.3g}"
    return "0" if x == 0 else f"{x:.1e}" if abs(x) < 1e-2 or abs(x) >= 1e4 else f"{x:.3g}"


VCLS = {"ok": "v-matches", "tol": "v-tol", "bad": "v-differs", "na": "v-na"}


def tracker_section(w, T, per, wf):
    """The validation tracker (nabla session's runs): results by group, step and category, then a card per scene."""
    R, steps, cats = T["rows"], T["steps"], T["cats"]
    by_step, by_cat = defaultdict(list), defaultdict(list)
    for r in R:
        by_step[r["step"]].append(r)
        by_cat[r["cat"]].append(r)

    def cols(rows):
        n = len(rows)
        a, b = defaultdict(int), defaultdict(int)
        for r in rows:
            a[kind(r.get("dverdict"))] += 1
            b[kind(r.get("verdict")) if not r.get("f64only") else "na"] += 1
        g64 = [r for r in rows if r.get("dgrad") is not None]
        g32 = [r for r in rows if r.get("grad") is not None]
        gtxt = lambda g, k: f"{sum(1 for r in g if r[k])} of {len(g)}" if g else "–"
        f32 = f'<td class="mix">{bar(b, n)}</td>' if any(not r.get("f64only") for r in rows) else '<td class="mix z">float64 only</td>'
        return (f"<td>{n}</td><td class=\"mix\">{bar(a, n)}</td>{f32}<td>{gtxt(g64, 'dgrad')}</td>"
                f"<td{'' if g32 else ' class=z'}>{gtxt(g32, 'grad')}</td>")

    w('<section class="stack" aria-labelledby="h-res"><h2 id="h-res">Results</h2>')
    w('<p class="meta"><b style="color:var(--ok)">■ match</b> · <b style="color:var(--tol)">■ within tolerance</b> · '
      '<b style="color:var(--bad)">■ differ</b> · <span style="color:#b3bac3">■ not run</span> · click a row to open it</p>')
    w('<div class="scroll"><table class="res"><thead><tr><th>Group, step, category</th><th>Scenes</th>'
      '<th class="mix">Engine in float64</th><th class="mix">Float32</th><th>Gradient, float64</th>'
      "<th>Gradient, float32</th><th>Check on main</th></tr></thead><tbody>")
    for g in T["groups"]:
        grows = [r for r in R if r["step"] in g["steps"]]
        mv = [per.get(x, {}).get("validate", (None, ""))[0] for x in g["steps"]]
        mg = [per.get(x, {}).get("gradcheck", (None, ""))[0] for x in g["steps"]]
        agg = lambda xs: f'{sum(x["passed"] for x in xs if x)}/{sum(x["scenes"] for x in xs if x)}' if any(xs) else None
        mtxt = " · ".join(t for t in (agg(mv), agg(mg)) if t) or "–"
        w(f'<tr class="grp" data-g="{esc(g["key"])}" tabindex="0" role="button" aria-expanded="false"><td><span class="chev" '
          f'aria-hidden="true"></span>{esc(g["title"])} <span class="cap">{esc(g["span"])}</span></td>{cols(grows)}'
          f'<td>{esc(mtxt)}</td></tr>')
        for s in g["steps"]:
            st = steps.get(str(s), {})
            main = per.get(s, {})
            mv = main.get("validate", (None, ""))[0]
            mg = main.get("gradcheck", (None, ""))[0]
            mtxt = " · ".join(f'{x["passed"]}/{x["scenes"]}' for x in (mv, mg) if x) or "–"
            w(f'<tr class="step" id="step-{s}" data-step="{s}" data-g="{esc(g["key"])}" hidden tabindex="0" role="button" aria-expanded="false"><td><span class="chev" '
              f'aria-hidden="true"></span>Step {s}: {esc(st.get("title", ""))}</td>{cols(by_step[s])}<td>{esc(mtxt)}</td></tr>')
            for c in cats:
                if c["step"] == s and by_cat[c["key"]]:
                    w(f'<tr class="cat" id="cat-{esc(c["key"])}" data-of="{s}" data-cat="{esc(c["key"])}" hidden tabindex="0" '
                      f'role="button" aria-expanded="false"><td><span class="chev" aria-hidden="true"></span>{esc(c["title"])}</td>'
                      f'{cols(by_cat[c["key"]])}<td></td></tr>')
                    w(f'<tr class="cards" data-cat="{esc(c["key"])}" hidden><td colspan="7"><p class="cap">{esc(c.get("line", ""))} '
                      f'Clips: MuJoCo C and engine overlaid, typical world then worst.</p><div class="grid">'
                      + "".join(card(r) for r in by_cat[c["key"]]) + "</div></td></tr>")
    w(f'<tr class="tot"><td><b>All {len(steps)} steps</b></td>{cols(R)}<td></td></tr></tbody></table></div></section>')
    notes = T.get("notes") or []
    if notes:
        w('<details class="older"><summary>About these results (the nabla session\'s notes)</summary><div class="stack">'
          + "".join(f"<p>{esc(n)}</p>" for n in notes) + "</div></details>")
    w = wf

    # search over every scene
    def lim(r):
        fm = max(r.get("fmed") or 0, r.get("cmed") or 0)
        fp = max(r.get("fp99") or 0, r.get("cp99") or 0, r.get("sp99") or 0)
        a = (r.get("dmed") or 0) / max(1e-5, 3 * fm)
        b = (r.get("dp99") or 0) / max(1e-3, 3 * fp)
        return max(a, b)
    gof = {x: g["key"] for g in T["groups"] for x in g["steps"]}
    w('<section class="stack" aria-labelledby="h-find"><h2 id="h-find">Find scenes</h2>')
    sel = lambda i, lab, opts: (f'<label>{lab}<select id="{i}">' + "".join(f'<option value="{v}">{t}</option>' for v, t in opts)
                                + "</select></label>")
    w('<div class="controls">'
      + sel("fg", "Group", [("", "all")] + [(g["key"], g["title"]) for g in T["groups"]])
      + sel("f64", "Float64", [("", "any"), ("ok", "match"), ("tol", "within tolerance"), ("bad", "differ")])
      + sel("f32", "Float32", [("", "any"), ("ok", "match"), ("tol", "within tolerance"), ("bad", "differ"), ("na", "not run")])
      + sel("fgr", "Gradient", [("", "any"), ("1", "passes"), ("0", "fails")])
      + sel("fh", "Difficulty", [("", "any"), ("50", "≥ 50% of the match limit"), ("20", "≥ 20%")])
      + '<label><input type="checkbox" id="fn"> with a note</label>'
      + '<input type="search" id="q" placeholder="scene name or words" aria-label="Search scenes">'
      + '<span class="count" id="count"></span></div>')
    w('<p class="meta">Difficulty: the float64 one-step error as a share of its match limit (3× the largest of MuJoCo C\'s own floors). A scene can '
      "still differ below 100% through contact counts or the free run. "
      "Sorted hardest first; click a column to sort, a scene to open its card.</p>")
    w('<div class="scroll"><table class="find"><thead><tr><th class="l" data-k="name">Scene</th><th data-k="step">Step</th>'
      '<th class="l" data-k="f64">Float64</th><th class="l" data-k="f32">Float32</th><th class="l" data-k="gr">Gradient</th>'
      '<th data-k="hard">Difficulty</th><th class="l">Note</th></tr></thead><tbody id="fbody">')
    rank = {"ok": 0, "tol": 1, "bad": 2, "na": 3}
    for r in sorted(R, key=lambda r: -lim(r)):
        dv, fv = r.get("dverdict") or "not run", ("not run" if r.get("f64only") else r.get("verdict") or "not run")
        gf = r.get("dgrad")
        h = lim(r)
        w(f'<tr data-sc="{esc(r["scene"])}" data-cat="{esc(r["cat"])}" data-g="{gof.get(r["step"], "")}" '
          f'data-f64="{kind(dv)}" data-f32="{kind(fv)}" data-gr="{"" if gf is None else int(gf)}" data-hard="{h:.4f}" '
          f'data-step="{r["step"]}" data-note="{1 if r.get("note") else 0}" '
          f'data-txt="{esc((r["scene"] + " " + r.get("what", "") + " " + (r.get("note") or "")).lower())}">'
          f'<td class="l"><code>{esc(r["scene"])}</code></td><td>{r["step"]}</td>'
          f'<td class="l" data-v="{rank[kind(dv)]}"><span class="pill {VCLS[kind(dv)]}">{esc(dv)}</span></td>'
          f'<td class="l" data-v="{rank[kind(fv)]}"><span class="pill {VCLS[kind(fv)]}">{esc(fv)}</span></td>'
          f'<td class="l" data-v="{"" if gf is None else int(gf)}">'
          + ("–" if gf is None else f'<span class="pill {"v-matches" if gf else "v-differs"}">{"passes" if gf else "fails"}</span>')
          + f'</td><td><span class="hbar"><i style="width:{min(h, 1) * 100:.0f}%;background:'
          f'{"var(--bad)" if h >= 1 else "var(--tol)" if h >= .5 else "var(--ok)"}"></i></span> {h * 100:.0f}%</td>'
          f'<td class="l cap note1">{esc((r.get("note") or "")[:90])}{"…" if len(r.get("note") or "") > 90 else ""}</td></tr>')
    w('</tbody></table></div><div class="pager" id="pager"></div></section>')


def card(r):
    sc = r["scene"]
    dv, fv = r.get("dverdict") or "not run", r.get("verdict") or "not run"
    gf = r.get("dgrad")
    flags = (["bad"] if kind(dv) == "bad" else []) + (["gfail"] if gf is False else []) + (["note"] if r.get("note") else [])
    vids = []
    if r.get("clips64"):
        vids.append(("float64", f"vid/{sc}.f64.mp4", r["clips64"]))
    if r.get("clips"):
        vids.append(("float32", f"vid/{sc}.f32.mp4", r["clips"]))
    if vids:
        tabs = "".join(f'<button class="tab" data-src="{u}" aria-pressed="{str(i == 0).lower()}">{n}</button>'
                       for i, (n, u, _) in enumerate(vids)) if len(vids) > 1 else ""
        c = vids[0][2]
        cap = (f"typical world {c['typ'][0]}: {num(c['typ'][1], True)} mm apart at the end; worst world {c['worst'][0]}: "
               f"{num(c['worst'][1], True)} mm" if c.get("typ") and c.get("worst") else "")
        miss = " · float32 clip not kept" if (r.get("f32same") or r.get("f32drop")) and not r.get("clips") else ""
        media = (f'<div class="vid"><video data-src="{vids[0][1]}" controls muted loop playsinline preload="none"></video>'
                 f'</div><div class="row cap">{tabs}<span>{esc(cap)}{miss}</span></div>')
    else:
        media = '<div class="vid"><div class="none">no clip</div></div>'
    pills = [f'<span class="pill {VCLS[kind(dv)]}">float64: {esc(dv)}</span>']
    if not r.get("f64only"):
        pills.append(f'<span class="pill {VCLS[kind(fv)]}">float32: {esc(fv)}</span>')
    if gf is not None:
        pills.append(f'<span class="pill {"v-matches" if gf else "v-differs"}">gradient {"passes" if gf else "fails"}</span>')
    if r.get("warp_ok") is not None:
        pills.append(f'<span class="pill v-na">{"as close as" if r["warp_ok"] else "less close than"} MuJoCo Warp</span>')
    dl = [("one step, float64 (median, p99)", f'{num(r.get("dmed"))}, {num(r.get("dp99"))}')]
    if not r.get("f64only"):
        dl.append(("one step, float32", f'{num(r.get("med"))}, {num(r.get("p99"))}'))
    dl += [("MuJoCo C's own floor", f'{num(r.get("fmed"))}, {num(r.get("fp99"))}'),
           ("contact count differs", f'{num(r.get("mism"))} of states (floor {num(r.get("cmism"))})'),
           ("free run, end apart (mm)", f'{num(r.get("end"), True)} median, {num(r.get("end90"), True)} p90 '
                                        f'(MuJoCo vs itself {num(r.get("fend"), True)}, {num(r.get("fend90"), True)})')]
    gb = r.get("dgradb") or {}
    if gb:
        dl.append(("gradient, float64", "; ".join(f"{k} {v[1] * 100:.0f}% of {v[2]}" if v[1] is not None
                                                     else f"{k} no usable directions" for k, v in gb.items() if v)))
    note = f'<p class="note">{esc(r["note"])}</p>' if r.get("note") else ""
    return (f'<article class="card" id="sc-{esc(sc)}" data-name="{esc(sc)}" data-f="{" ".join(flags)}">{media}<div class="body">'
            f'<div class="name">{esc(sc)}</div><div class="what">{esc(r.get("what", ""))}</div>'
            f'<div class="row">{"".join(pills)}</div><dl class="num">'
            + "".join(f"<dt>{esc(a)}</dt><dd>{esc(b)}</dd>" for a, b in dl) + f"</dl>{note}</div></article>")


P2P_CHECKS = {   # play2perfect tools/p2pcheck.py's checks (float64), newest engine first
    "s_float": "Play2Perfect's pool objects under the floating Shadow hand",
    "s_arm2": "Play2Perfect's pool objects, the Shadow hand on the KUKA arm",
    "s_lpeg05": "stage 2: an L-peg of two boxes into a socket of five boxes, 0.5 mm clearance per side, the Sharpa hand "
                "on the arm, native CCD off; the peg put into or just above the hole every 10 steps; gradient in exact "
                "mode (clamp_kv 1)",
}


def p2p_checks(w):
    """The Play2Perfect checks against MuJoCo C (parity/results/<sha>-p2p.json, from collect.py): the newest result of
    each check, one control step from MuJoCo's own states; the engine's p99 against MuJoCo's floor (its own change
    from a state nudged by 1e-12, or its tight GJK/EPA)."""
    latest = {}
    for f in RES.glob("*-p2p.json"):
        sha = f.name.split("-")[0]
        try:
            t = int(git("log", "-1", "--format=%ct", sha))
        except subprocess.CalledProcessError:
            continue
        for name, v in json.loads(f.read_text()).items():
            if name not in latest or t > latest[name][0]:
                latest[name] = (t, sha, v)
    if not latest:
        return
    w('<section class="stack" aria-labelledby="h-p2pc"><h2 id="h-p2pc">Play2Perfect scenes against MuJoCo C</h2>')
    w('<p class="meta">float64 · one control step from MuJoCo\'s own trajectory · passes when the engine\'s p99 is within '
      "3x MuJoCo's own floor (its change from a state nudged by 1e-12) · play2perfect tools/p2pcheck.py</p>")
    w('<div class="scroll"><table><thead><tr><th>Check</th><th class="l">Scene</th><th>Engine</th>'
      "<th>Object position p99, hand on it (engine / floor)</th><th>Object on the table only</th><th>Gradient</th>"
      "<th>Verdict</th></tr></thead><tbody>")
    m = lambda d: (f'{d["pos"]["engine_p99"]:.0e} / {d["pos"]["floor_p99"]:.0e} m' if d else "–")
    for name in sorted(latest, key=lambda n: (n not in P2P_CHECKS, list(P2P_CHECKS).index(n) if n in P2P_CHECKS else 0, n)):
        t, sha, v = latest[name]
        g = v.get("grad") or {}
        gs = (f'{g.get("pass", 0) + g.get("pass_vs_tight", 0) + g.get("pass_trend", 0)}/{sum(g.values())}'
              if g else "–")
        w(f"<tr><td><code>{esc(name)}</code></td><td class=\"cap l\" style=\"white-space:normal;min-width:24em\">"
          f"{esc(P2P_CHECKS.get(name, ''))}</td><td><code>{esc(sha[:7])}</code> "
          f"{esc(datetime.fromtimestamp(t).strftime('%-d %b'))}</td><td>{m(v['one_step'].get('hand'))}</td>"
          f"<td>{m(v['one_step'].get('table'))}</td><td>{gs}</td>"
          f'<td>{"passes" if v.get("pass") else "fails"}</td></tr>')
    w("</tbody></table></div></section>")


def history(w, T):
    """How the engine got here: accuracy as the contact fixes went in, and the cases (scene steps) it handles."""
    R = T["rows"]
    w('<section class="stack" aria-labelledby="h-hist"><h2 id="h-hist">How the engine got here</h2>')
    w('<div class="two"><div class="scroll"><table><thead><tr><th>Engine (212-scene set)</th><th>Match</th><th>Gradient</th>'
      "</tr></thead><tbody>"
      + "".join(f"<tr><td>{esc(a)}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in EARLY)
      + f"<tr><td><b>Today</b> ({len(R)} scenes, f64)</td>"
      f"<td><b>{sum(kind(r.get('dverdict')) in ('ok', 'tol') for r in R)}</b></td>"
      f"<td><b>{sum(1 for r in R if r.get('dgrad'))}</b></td></tr></tbody></table></div>")
    w('<div class="scroll"><table><thead><tr><th>Cases</th><th>Steps</th><th>Match f64</th><th class="l">Engine change it needed</th>'
      "</tr></thead><tbody>")
    for g in T["groups"]:
        n = sum(1 for r in R if r["step"] in g["steps"])
        ok = sum(1 for r in R if r["step"] in g["steps"] and kind(r.get("dverdict")) in ("ok", "tol"))
        w(f'<tr><td>{esc(g["title"])}</td><td class="cap">{esc(g["span"].replace("steps ", ""))}</td>'
          f'<td>{ok}/{n}</td><td class="cap l" style="white-space:normal">{esc(NEEDS.get(g["key"], ""))}</td></tr>')
    w("</tbody></table></div></div></section>")

CSS = """
:root{--paper:#fff;--card:#fff;--ink:#1c2430;--muted:#5d6876;--line:#dfe3e8;--wash:#f1f3f5;--accent:#23467a;
--eng:#1f9e54;--ok:#1b7f5c;--ok-bg:#e3f3ec;--tol:#2f66a8;--tol-bg:#e4edf8;--bad:#b8352b;--bad-bg:#f9e5e2;--na:#6b7480;
--na-bg:#eceef1;--sans:"IBM Plex Sans",Inter,system-ui,-apple-system,"Segoe UI",sans-serif;
--mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;color-scheme:light}
*{box-sizing:border-box}html{scrollbar-gutter:stable}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 var(--sans)}
main{max-width:1240px;margin:0 auto;padding:36px 22px 80px;display:flex;flex-direction:column;gap:30px}
h1{display:flex;align-items:center;gap:12px;font-size:30px;line-height:1.2;margin:0;font-weight:600;letter-spacing:-.01em;text-wrap:balance}
h2{font-size:20px;margin:0;font-weight:600}p{margin:0;max-width:74ch}a{color:var(--accent)}a.clips{font-weight:400;font-size:13px;margin-left:6px}
code{font:500 13px var(--mono)}.two{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.4fr);gap:18px}@media (max-width:900px){.two{grid-template-columns:1fr}}table.ops td{vertical-align:middle}html{scroll-behavior:auto}tr.cards>td{background:#fafbfc;white-space:normal;text-align:left;padding:14px}tr.cards .grid{margin-top:8px}.controls label{font-size:13.5px;color:var(--muted);display:flex;gap:6px;align-items:center}.controls select{font:inherit;font-size:13.5px;padding:3px 6px;border:1px solid var(--line);border-radius:6px;background:#fff;color:var(--ink)}.hbar{display:inline-block;width:60px;height:6px;background:var(--wash);border-radius:3px;vertical-align:middle;overflow:hidden}.hbar i{display:block;height:100%}table.find td.note1{white-space:normal;min-width:14em;max-width:22em;font-size:12.5px}table.find tbody tr:hover td{background:#f5f7f9}table.ops td:nth-child(2),table.ops th:nth-child(2){text-align:right}table.ops td.big{font-size:20px;font-weight:600}table.ops td.cap{font-size:13.5px}table td.l,table th.l,table.ops td.cap,table.ops th:nth-child(3),table.ops th:nth-child(5){text-align:left}table.ops td.cap{white-space:normal}table.hz td{vertical-align:top;text-align:left!important;font-size:13.5px}table.hz th{text-align:left!important}table.hz td:first-child{white-space:nowrap}.logo svg{width:40px;height:40px;display:block}.pager{display:flex;flex-wrap:wrap;gap:4px;align-items:center;margin:10px 0 0;font-size:13.5px}.pager button{font:inherit;min-width:32px;height:30px;padding:0 8px;border:1px solid var(--line);border-radius:6px;background:#fff;color:var(--ink);cursor:pointer}.pager button[aria-current]{background:var(--ink);border-color:var(--ink);color:#fff}.pager button:disabled{opacity:.4;cursor:default}.pager span{color:var(--muted);margin-left:8px}
.stack{display:flex;flex-direction:column;gap:12px}
.tabbox{border:1px solid var(--line);border-radius:6px;padding:0 22px 26px;background:#f1f3f6}
.tabbox>.panel{padding-top:22px}
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--line);margin:0 -22px;padding:0 14px}
.tabs button{font:inherit;font-size:15px;font-weight:500;padding:8px 16px;border:0;border-bottom:2px solid transparent;
background:none;color:var(--muted);cursor:pointer;margin-bottom:-1px}
.tabs button[aria-selected=true]{color:var(--ink);border-bottom-color:var(--accent)}
.tabs button:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
.panel{gap:30px}.panel[hidden]{display:none}
.upd{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:14px;align-items:start}
.upd article{border:1px solid var(--line);border-radius:10px;padding:14px 16px;background:var(--card);
box-shadow:0 1px 2px rgba(20,30,45,.05)}
.upd h3{font-size:16px;font-weight:600;margin:0 0 2px;display:flex;gap:10px;align-items:baseline}
.upd .tag{font:500 13px var(--mono);color:var(--accent);min-width:3.6em}
.upd ul{margin:6px 0 0;padding-left:20px}.upd li{font-size:14.5px;margin:0 0 3px}
.upd p.cap{margin-left:calc(3.6em + 10px)}.lede{font-size:17px}.meta{color:var(--muted);font-size:14px}
.cap{font-size:12.5px;color:var(--muted)}
.pbox{padding:0 0 0 20px;max-width:86ch;margin:0}
.pbox li{margin:0 0 6px;font-size:14.5px}
.tiles{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px}
@media (max-width:900px){.tiles{grid-template-columns:repeat(3,minmax(0,1fr))}}
.top{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
.updated{color:var(--muted);font-size:13.5px;white-space:nowrap}
.tile{border-left:3px solid var(--line);padding:2px 0 2px 12px}
.tile b{display:block;font-size:26px;font-weight:600;font-variant-numeric:tabular-nums;line-height:1.15}
.tile span{color:var(--muted);font-size:13.5px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14.5px;font-variant-numeric:tabular-nums}
th,td{padding:7px 12px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal;min-width:240px}
thead th{font-weight:500;color:var(--muted);font-size:13px;border-bottom:1px solid var(--ink)}
td.mix,th.mix{width:26%;text-align:left}
tr.step{cursor:pointer}tr.step td:first-child{padding-left:28px}
tr.step:hover td,tr.step:focus-visible td,tr.grp:hover td,tr.grp:focus-visible td{background:#f5f7f9}
tr.step:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
tr.scene td:first-child{padding-left:30px}tr.tot td{border-top:2px solid var(--line);border-bottom:0}
.chev{display:inline-block;width:0;height:0;margin:0 9px 1px 1px;border-style:solid;border-width:5px 0 5px 7px;border-color:transparent transparent transparent currentColor;transition:transform .15s}
tr[aria-expanded="true"] .chev{transform:rotate(90deg)}
.bar{display:flex;width:100%;max-width:220px;height:9px;border-radius:5px;overflow:hidden;background:var(--na-bg)}
.bar i{display:block;height:100%}
.ks{display:flex;gap:10px;margin-top:4px;font-size:13px}.k.ok{color:var(--ok)}.k.tol{color:var(--tol)}.k.bad{color:var(--bad)}.k.na{color:var(--na)}
.pill{font-size:12.5px;font-weight:500;padding:2px 9px;border-radius:999px;white-space:nowrap}
.v-matches{color:var(--ok);background:var(--ok-bg)}.v-tol{color:var(--tol);background:var(--tol-bg)}
.v-differs{color:var(--bad);background:var(--bad-bg)}.v-na{color:var(--na);background:var(--na-bg)}
.tkey{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13.5px}.tkey span{display:inline-flex;align-items:center;gap:6px}
.tkey i{width:12px;height:12px;border-radius:3px;display:inline-block}
.tchart{display:flex;flex-direction:column;gap:10px}
.tr{display:grid;grid-template-columns:minmax(14em,24em) minmax(0,1fr);gap:4px 16px;align-items:center}
.tl{font-size:14px}.tl span{display:block;font-size:12.5px;color:var(--muted)}
.tb{display:flex;height:20px;margin:2px 0}
.tb i{display:flex;align-items:center;justify-content:flex-end;padding-right:6px;min-width:34px;height:100%;border-radius:4px}
.tb i b{font:500 12px var(--sans);color:#fff}
table.tw th,table.tw td{text-align:left;white-space:normal}
h3{font-size:16px;margin:6px 0 0;font-weight:600}
.ptl{list-style:none;margin:0;padding:0;border-left:2px solid var(--line);max-width:90ch}
.ptl li{position:relative;padding:0 0 12px 18px;font-size:14.5px}
.ptl li::before{content:'';position:absolute;left:-6px;top:7px;width:10px;height:10px;border-radius:50%;background:var(--na)}
.ptl li.ok::before{background:var(--ok)}.ptl li.bad::before{background:var(--bad)}
.ptl time{display:block;font-size:12.5px;font-weight:600;color:var(--muted)}
details.older>summary{cursor:pointer;color:var(--muted);font-size:14px;margin:4px 0 10px}

tr.grp{cursor:pointer}tr.grp td{font-weight:600}
tr.cat{cursor:pointer}tr.cat td:first-child{padding-left:52px;color:var(--muted)}tr.cat:hover td,tr.cat:focus-visible td{background:#f6f8fb}
td.z{color:#b3bac3}
.controls{position:sticky;top:0;z-index:5;background:var(--paper);padding:10px 0;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center}
.group{display:flex;flex-wrap:wrap;gap:6px;align-items:center}.group>span{font-size:13px;color:var(--muted);margin-right:2px}
button.chip,button.tab{font:inherit;font-size:13.5px;padding:4px 11px;border-radius:999px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
button.tab{font-size:12px;padding:1px 8px}
button.chip[aria-pressed=true],button.tab[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:#fff}
input[type=search]{font:inherit;font-size:14px;padding:5px 10px;border:1px solid var(--line);border-radius:8px;background:var(--card);width:190px}
.count{font-size:13.5px;color:var(--muted);margin-left:auto}
details.sgrp{border-top:1px solid var(--line);padding-top:8px}
details.sgrp>summary{cursor:pointer;list-style:none;display:flex;gap:12px;align-items:baseline}
details.sgrp>summary::-webkit-details-marker{display:none}
details.sgrp>summary::before{content:'\\25B8';color:var(--muted)}details.sgrp[open]>summary::before{content:'\\25BE'}
.stepsec{display:flex;flex-direction:column;gap:10px;margin:18px 0;scroll-margin-top:70px}
.catsec{display:flex;flex-direction:column;gap:8px;scroll-margin-top:70px}
.eyebrow{font-size:12.5px;color:var(--muted);font-weight:500;letter-spacing:.04em;text-transform:uppercase}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}
@media (max-width:520px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;display:flex;flex-direction:column;min-width:0}
.card .vid{position:relative;aspect-ratio:4/3;background:var(--wash)}
.card video{width:100%;height:100%;display:block;object-fit:contain;background:#000}
.card .none{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:var(--muted);font-size:14px}
.card .body{padding:10px 12px 12px;display:flex;flex-direction:column;gap:7px}
.card .name{font:500 13px var(--mono);overflow-wrap:anywhere}.card .what{font-size:14px;line-height:1.4}
.card .row.cap{padding:6px 12px 0}
.row{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.note{font-size:13.5px;background:var(--wash);border-radius:6px;padding:6px 9px;margin:0}
dl.num{display:grid;grid-template-columns:minmax(10em,max-content) minmax(0,1fr);gap:3px 12px;margin:0;font-size:13px;font-variant-numeric:tabular-nums}
dl.num dt{color:var(--muted)}dl.num dd{margin:0;font-family:var(--mono);font-size:12.5px;overflow-wrap:anywhere}
@media (max-width:700px){.tr{grid-template-columns:1fr}}
"""

if __name__ == "__main__":
    main()
