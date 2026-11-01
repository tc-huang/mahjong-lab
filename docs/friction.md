# Friction in the simulation

English | [繁體中文](friction_zh_hant.md)

Which friction values the simulation gives each contact, how the simulators
combine them, and what published data they rest on. No friction here has been
measured on this project's own jaws, tiles, pad or trays; every value is
either a published figure or a simulator default, and the sections below say
which.

## What each contact uses

| Contact                        | Static / dynamic  | Where it is set                                                                                                                                              | Basis                                                         |
| ------------------------------ | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------- |
| the jaws and the wrist mount   | 0.25 / 0.2        | `JAW_FRICTION` in `assets/robots/so_follower/build_so_follower.py`, on `/so101/Physics/PhysicsMaterial_1`; MuJoCo `priority` 1, PhysX combine mode `min`      | the middle of Stoimenov et al.'s dry PLA on steel, see below  |
| the trays and the rack         | 0.25 / 0.2        | `PLA_FRICTION` in `scripts/lightbox/build_trays.py`; `bind_pla_physics` binds it with MuJoCo `priority` 1 and PhysX `min`, as the jaws have them             | the same figures                                              |
| a tile                         | 0.5 / 0.4         | `scripts/mahjong/build_mahjong.py`, recorded in `assets/objects/mahjong/metadata.json` as provisional                                                        | none; a placeholder                                           |
| the foam pad and the light box | none authored     |                                                                                                                                                              | the simulator's default                                       |

The jaws' other contact parameters, torsional friction 0.005, rolling
friction 0.0005, `condim` 6, `priority` 1 and `solref` 0.01, stay those of
MuJoCo Menagerie's `so101.xml`.

The jaw and tray values are v0's. v1's scene (`scripts/mahjong/scene/`) writes
the arm, tiles and tray without their materials, so every contact there takes
the simulator's default, and the two simulators differ:

| Simulator                        | Default friction                                    |
| -------------------------------- | --------------------------------------------------- |
| Isaac Lab (PhysX)                | static 0.5, dynamic 0.5                             |
| Newton, with MuJoCo-Warp         | μ = 1.0                                             |

Before 2026-10-03 the jaws used μ = 1.0 from Menagerie's `so101.xml`, whose
`collision_gripper` class has no stated source.

## How the simulators combine two shapes' friction

**MuJoCo** (Newton's solver). If one of two geoms has the higher `priority`,
its friction coefficients are used. Otherwise each coefficient is the larger
of the two. The jaws, trays and rack have `priority` 1, so against a tile only
their own value applies and the tile's does not enter.

**Newton's USD importer** reads one friction coefficient: a shape's `mu` is the
material's `physics:dynamicFriction` (`import_usd.py:3982` in Newton 1.6.0),
so `physics:staticFriction` has no effect there. A shape with no material gets
`ShapeConfig.mu`, which defaults to 1.0.

**PhysX** reads both `physics:staticFriction` and `physics:dynamicFriction`. If
the dynamic value is above the static, the static is raised to match. Two
materials' friction is combined by `PxCombineMode`, `eAVERAGE` by default. When
the two materials' modes differ the effective mode is the larger of the two,
and the enum orders them `eAVERAGE` 0, `eMIN` 1, `eMULTIPLY` 2, `eMAX` 3, so a
jaw set to `min` beats a tile left at `average`: the contact takes the lesser
of the two materials' friction. With the tile's own 0.4 above the jaw's 0.2,
that is the jaw's, as in MuJoCo. Without `min`, PhysX would average the two to
0.3.

The PhysX result above follows from the documentation. The arm has not been
run in PhysX with the jaw values; it has in Newton.

## The data behind 0.25 and 0.2

Stoimenov et al. (2024) pressed 3D-printed PLA specimens against a steel
counter body, dry, at 30 to 70 N. Read from its Figures 9 and 10:

| Normal load | Static COF | Kinetic COF |
| ----------- | ---------- | ----------- |
| 30 N        | 0.30       | 0.23        |
| 50 N        | 0.22       | 0.18        |
| 70 N        | 0.20       | 0.14        |

The jaw values 0.25 and 0.2 are chosen inside the static range 0.20 to 0.30
and the kinetic range 0.14 to 0.23, on the low side on purpose: a simulator
that holds a tile better than the real arm teaches grasps the arm drops,
while one that holds it worse only makes simulated grasps harder. The choice
is a judgment; the paper does not give it.

What does not carry over:

- The counter body is steel, not a mahjong tile.
- The specimens are 10 mm cylinders whose contact face was sanded to
  Ra 0.123 µm, not an as-printed surface like the jaws'.
- Both coefficients fall as the load rises, from 30 to 70 N. A grasp's normal
  force is not known, so the load that applies is not either.

## Sources

Retrieved 2026-11-01.

- [MuJoCo Menagerie `robotstudio_so101/so101.xml`](https://github.com/google-deepmind/mujoco_menagerie/blob/main/robotstudio_so101/so101.xml),
  reliability tier 2, a model published by the maintainers. `collision_gripper`
  has `friction="1 5e-3 5e-4"`, `condim="6"`, `priority="1"` and
  `solref="0.01 1"`. Caveat: no comment in the file gives a source for the
  friction.
- [Contact parameters in MuJoCo's Modeling documentation](https://mujoco.readthedocs.io/en/stable/modeling.html),
  tier 1, official documentation. Gives the higher-priority rule and the
  element-wise maximum at equal priority. Caveat: none.
- [Stoimenov et al., "Static and Kinetic Friction of 3D Printed Polymers and Composites", Tribology in Industry 46(1), 97-106, 2024](https://tribology.rs/journals/2024/2024-1/9-1546.pdf),
  tier 1, a peer-reviewed journal. Caveat: the PLA values are read from bar
  charts in Figures 9 and 10, so they are read to the figures' two decimals;
  see the list above for what does not carry over.
- [PhysX 5.6.1 `PxMaterial`](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_api_build/classPxMaterial.html)
  and [`PxMaterial.h`](https://github.com/NVIDIA-Omniverse/PhysX/blob/release/5.6.1/physx/include/PxMaterial.h),
  tier 1, official API documentation and header. Gives the `eAVERAGE` default,
  the maximum rule for differing modes and the enum order. Caveat: the PhysX
  bundled with Isaac Sim 6.1 may be another version; this was not checked
  there.
- [Newton 1.6.0 `import_usd.py`](https://github.com/newton-physics/newton/blob/v1.6.0/newton/_src/utils/import_usd.py)
  and [`builder.py`](https://github.com/newton-physics/newton/blob/v1.6.0/newton/_src/sim/builder.py),
  tier 1, the code itself. Gives `mu` from `physics:dynamicFriction` and the
  default `ShapeConfig.mu` of 1.0. Caveat: version 1.6.0 only.
- [Isaac Lab `physics_materials_cfg.py`](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/sim/spawners/materials/physics_materials_cfg.py),
  tier 1, the code itself. Gives the default static and dynamic friction of
  0.5. Caveat: read on the `main` branch, not the version this project pins.

## Not known

- The friction of PLA jaws on a mahjong tile, of a tile on the foam pad, and of
  a tile on the black PLA trays and rack. A tilt test on an incline was once
  drafted to measure them and removed before it was run; its last version is
  in git at `8c1483f`, under `experiments/todo/friction/`.
- If the real arm lets a tile slip or turn between the jaws where the
  simulated arm holds it, the real friction is below the simulated 0.2.
- How simulated grasp success depends on the jaw value is in
  [Jaw friction](../assets/robots/so_follower/docs/physical_model.md#jaw-friction).
