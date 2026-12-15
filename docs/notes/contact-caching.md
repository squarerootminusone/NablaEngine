# Contact caching across substeps (design note, not implemented)

Status: proposal. It changes the physics, so it is not part of `feat/p2p-collision-speed`, whose changes are exact (the
same contacts and the same gradients to float rounding).

## What it is

PhysX keeps a persistent contact manifold per shape pair. While the pair's relative pose changes little, it does not
run the narrow phase again. It moves the cached contact points with the two bodies and recomputes only their
separation. The narrow phase runs again when a point drifts past a tolerance, when the relative rotation exceeds a
threshold, or when the manifold ages out.

In this engine the costly narrow phases are the cylinder pairs (GJK, EPA and multicontact, in double in the forward)
and the box-box primitive. They run in every substep of the forward. In the backward they are replayed over duals once
per pose direction of each contact (`cyc_adj`, `ADJ_BOX_BOX_PRIM`).

## Where it would hook in

- **Forward (`substep_pre`, collision phase).** Each cached contact keeps its pair and slot, its two witness points in
  the geoms' local frames (`l1`, `l2`) and its normal in geom 1's frame (`n_l`): 9 floats. That fits next to the
  contact table in `Hand`, the split forward's per-world work record, which persists across the substeps of one
  launch. At substep `k > 0`:
  - A pair in the cache whose relative pose moved less than a threshold since the cache was filled gets
    `n = R1 n_l` and `p_i = R_i l_i + x_i`. Its distance is `d = n . (p2 - p1)` and its position is the midpoint. Only
    the other candidates go through `collide_pair`.
  - The broad phase stays as it is, so new pairs still enter.
  - Natural refresh points: every control step's first substep, a cached `d > margin`, a point that has slid more than
    a fraction of the geom size, or more than about 5 degrees of relative rotation.
- **Tape.** A cached contact's record needs `l1`, `l2`, `n_l` and a flag. Otherwise the adjoint cannot know that
  substep `k` used the cache. That adds about 10 words per contact to `REC_WORDS` (`forest_engine.tape`).
- **Backward (`adj_contact_geom`).** A flagged contact takes a closed-form branch instead of the replay:
  - `d`, `pos` and the frame are explicit functions of the two poses.
  - The VJP onto `(x1, R1, x2, R2)` is a few cross products: `xbar_i` from `pbar` and `dbar n`; `tbar_i` from
    `(R_i l_i) x (...)`; the normal rotates with geom 1.
  - It is lane-local and costs about 100 flops, against tens of thousands for a GJK/EPA replay over duals.

## Gradient terms it drops

Inside a cache lifetime, the closest features are frozen in the bodies' frames, so the gradient loses:

- the sliding of the witness points along the surfaces as the poses change (`d l_i / d pose`). For a cylinder rim or a
  capsule on a face this is the rolling term. Its contribution to `d d / d pose` is zero at the true closest points
  (the envelope theorem), so the distance gradient stays first-order exact. The position and frame tangents lose it.
- the normal's turning with the feature choice (`d n_l / d pose`). An edge-edge or rim contact turns its normal as the
  bodies rotate; the cached normal turns only with geom 1.
- the multicontact's clipping changes (the polygon clip's points moving along edges).

The exact gradient of the cached forward is still exact. It is a different forward: a contact at substep `k` sits where
the substep-0 narrow phase put it, moved rigidly. The error is second order in the relative motion over the cache
lifetime. At 6.67 ms substeps and fingertip speeds of 0.1 m/s that is about 0.7 mm of travel per substep.

## Expected gain (tools scene, 1,024 worlds, GH200)

- **Forward.** With the cache filled at each control step's first substep and reused for the other two, the cylinder
  and box narrow phases run once instead of three times per control step. The measured `k_pre` premium over the cube
  is about 0.72 ms per substep; that would fall to roughly a third.
- **Backward.** Cached contacts (two of every three substeps) need no replay at all. Only the first substep's contacts
  replay, through the cooperative passes of `forest_engine.contact_coop`. The contact part of `k_adjoint` would fall
  to about a third of its value after `contact_coop`.
- **Risk.** The cache changes contact timing: a contact whose witness slides off an edge between refreshes is late by
  up to two substeps. That has to be checked against MuJoCo C with `p2pcheck` (expect one-step errors above today's
  floor) and in training.

## Verification plan if built

- A switch, e.g. `$DK_CONTACT_CACHE`, with the text unchanged at 0.
- `p2pcheck` against MuJoCo C, to measure the forward's new error.
- `p2pcheck --grad` against central differences of the cached engine itself. The gradient must match its own forward.
- A short training A/B of success against update time.
