# Incline test: friction between the jaws and a mahjong tile

English | [繁體中文](README_zh_hant.md)

> [!NOTE]
> **A draft, not yet run.** Up to 2026-10-23 the real arm has run only a
> dozen or so episodes, and none showed a tile sliding or turning between the
> jaws where the simulation holds it, so nothing was measured. Run this plan
> once that happens.

Measures the static and kinetic friction coefficients between the SO
follower's PLA jaws and a mahjong tile on an incline, to replace the values in
the simulation that have no source. Unless noted otherwise, commands run from
the repository root.

## Why measure it

The friction of the jaws' collision shapes in the simulation was μ = 1.0,
taken from MuJoCo Menagerie's `so101.xml`, which gives no source for it. The
jaws' collision shapes have `priority 1`, and MuJoCo lets the geom with the
higher priority set the contact parameters, so when a jaw touches a tile only
the jaw's value applies and the tile's own 0.4 has no effect. A journal paper
measured dry friction of 3D-printed PLA at about 0.20 to 0.30 static and 0.14
to 0.23 kinetic (against steel), several times lower than 1.0.

Since 2026-10-03 the arm's own USD gives the jaws the middle of those ranges,
0.25 static and 0.2 kinetic (`JAW_FRICTION` in
`assets/robots/so_follower/build_so_follower.py`; the reasons are in
[so_follower's jaw friction](../../../assets/robots/so_follower/docs/physical_model.md#jaw-friction)),
and v0's scenes used them. They are plausible in magnitude and deliberately
on the low side, not measured: PLA on steel is not PLA on a mahjong tile.
v1's scene (`scripts/mahjong/scene/`) strips the arm, tiles and tray of their
materials, so a jaw on a tile takes the simulator's default: 0.5 in PhysX and
1.0 in Newton's MuJoCo-Warp (`src/mahjong_lab/docs/design.md`, "Friction of
tiles and jaws"). The two disagree and neither has a basis. **Once the real arm lets
a tile slide or turn between the jaws where the simulation holds it through
the same motion**, measure it as this README describes and use the measured
values.

Source: [MuJoCo Menagerie `robotstudio_so101/so101.xml`](https://github.com/google-deepmind/mujoco_menagerie/blob/main/robotstudio_so101/so101.xml),
reliability tier 2, a model published by the maintainers; caveat: the
friction of `collision_gripper` has no stated source.

Source: [Contact parameters in MuJoCo's Modeling docs](https://mujoco.readthedocs.io/en/stable/modeling.html),
reliability tier 1, official documentation; caveat: none.

Source: [Stoimenov et al., Tribology in Industry 46(1), 2024](https://tribology.rs/journals/2024/2024-1/9-1546.pdf),
reliability tier 1, a peer-reviewed journal; caveat: it measures PLA against
ground steel under 30 to 70 N, not against a mahjong tile, so only the order
of magnitude carries over.

## What to measure

The jaws close from above across the tile's 22 mm width
(`src/mahjong_lab/scripted/grasp.py`, as v0's did), so they touch the tile's two sides,
29 mm high by 17 mm thick. The tile's white and green layers count as one
material.

| Code | Pair                 | Tile face touching | Where the simulation uses it        | Needed   |
| ---- | -------------------- | ------------------ | ----------------------------------- | -------- |
| A    | jaw PLA on tile      | side (29 × 17 mm)  | the jaws' collision material        | yes      |
| B    | tile on the foam pad | back (29 × 22 mm)  | contact between tile and foam pad   | optional |
| C    | tile on black PLA    | back (29 × 22 mm)  | contact between tile and tray, rack | optional |

## How it works

On an incline at angle θ, a resting object presses on it with mg cos θ and is
pulled down along it by mg sin θ. Raise the incline until the object starts
to slide, and tan θ at that moment is the static friction coefficient μs,
whatever the mass. Start the object sliding first, then find the smallest
angle at which it keeps sliding all the way: tan θ there is about the kinetic
coefficient μk.

Both are needed because the two simulators read different values: Newton
(MuJoCo) has a single μ, taken from the USD material's
`physics:dynamicFriction` (Newton 1.6.0 `import_usd.py:3982`), while PhysX
uses both `physics:staticFriction` and `physics:dynamicFriction`.

The angle comes from a height, not a phone's level: phone apps differ in
their zero offset and sign convention, which makes mistakes easy. With the
board's underside raised by h at a distance L from the pivot, the board meets
the table at θ = asin(h / L). With L = 300 mm and h read to 0.5 mm, the angle
is off by about 0.1°; around θ = 15°, μ is off by about 0.002. A table that
is not level tilts the angle one way when measured forward and the other way
when reversed, so for every condition the whole setup is turned half around
on the table and half the trials go each way; the analysis script cancels the
table's tilt.

A tile on its side has its center of mass 11 mm up (half its 22 mm width),
with its 29 mm edge along the incline. It tips forward only at
tan θ = 14.5 / 11 = 1.32, so any μ below 1.32 slides first, and even the
simulation's old 1.0 can be measured.

## What you need

| Item                               | Spec and use                                                                                                                    |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Coupon `friction_coupon.stl`       | printed, stands in for the jaw's surface; pair C needs one more printed in the black filament                                   |
| Load cap `friction_load_cap.stl`   | printed, fits over a tile on its side to hold weights; any filament                                                             |
| Stiff board                        | at least 35 cm long, flat and rigid, such as acrylic, glass or a cutting board; flat if no gap shows under a steel rule on edge |
| Rulers                             | a tape or long rule to measure L, and a steel rule standing upright to read h, marked to under 1 mm                             |
| Heavy object                       | holds the board's lower edge as a pivot so the board turns without sliding, such as a stack of books                            |
| Double-sided tape                  | holds the coupon on the board                                                                                                   |
| Isopropyl alcohol, lint-free wipes | clean the contact surfaces                                                                                                      |
| Kitchen scale                      | weighs the load cap and weights together                                                                                        |
| Coins or nuts                      | weights, at most 30 mm across to fit in the load cap                                                                            |
| Mahjong tiles                      | 2 or 3 from the same set, used in turn                                                                                          |
| Towel                              | under the board's low end to catch the tile                                                                                     |

## 1. Print the props

```
uv run experiments/todo/friction/build_friction_props.py
```

This writes `experiments/todo/friction/friction_coupon.stl` (64 × 64 × 4 mm) and
`friction_load_cap.stl` (43.2 × 33.2 × 13 mm), both gitignored.

### The coupon: the same surface as the jaws

Friction depends on the surface, so the coupon should copy the jaws' contact
surface as closely as it can:

1. **The same spool and print settings** (layer height, nozzle temperature,
   walls, speed) as the jaws were printed with.
2. **The same kind of face.** Look at the face that grips the tile on the
   fixed jaw (the SO-100's `Updated_Wrist_Camera_Insert`) and the moving jaw,
   and tell which kind it is:

   | The inside of the jaw shows        | Face   | How to print the coupon                                               | Face to use            |
   | ---------------------------------- | ------ | --------------------------------------------------------------------- | ---------------------- |
   | parallel layer lines               | wall   | stand it up in the slicer, its 64 × 4 mm edge on the bed, with a brim | either 64 × 64 mm face |
   | the print bed's texture            | bottom | flat                                                                  | the face on the bed    |
   | top-surface lines in one direction | top    | flat                                                                  | the face up            |

   If the two jaws have different faces, print both kinds and measure them
   separately.

3. The coupon is square, so turning it 90° on the board changes the
   direction of its layer lines: one coupon measures both "lines along the
   incline" and "lines across it". In a real grasp, gravity pulls the tile
   down along the fingers; how the jaw's layer lines run against the fingers
   tells which of the two is closer. Measure both, and if they differ a lot,
   note which is which.

For pair C, print the coupon with the black filament the trays and rack were
printed with, choosing the face as the tray pocket's floor.

### The load cap

Print it as the STL is oriented, without supports: the pocket opens
downward, and its top is a 17.6 mm bridge. Try it on a tile's side once
printed; it should go on and off easily. If it is too tight or too loose,
change `CAP_CLEARANCE` in `build_friction_props.py` and print it again.

## 2. Set up

1. Wipe the coupon and the tile with isopropyl alcohol and leave them to dry
   for 5 minutes. From then on, hold them by the edges only: skin oil on a
   contact surface changes its friction.
2. Tape the coupon flat on the upper half of the board, at least 10 cm from
   the lower edge, with all four corners down.
3. Lay the board flat on the table with its lower edge against the heavy
   object; that edge is the pivot.
4. Mark the board's underside about 300 mm (L) from the pivot, measure L to
   1 mm with the tape, and write down the actual value.
5. Stand the steel rule upright next to the mark, zero on the table, and tape
   it to a box. When the board is raised, read the height h of its underside
   on this rule.
6. Lay the towel on the table below the coupon.
7. Write down the room's temperature and humidity, for comparison later.

## 3. Measure static friction

Each trial:

1. Stand a tile on its side on the coupon, its 29 mm edge along the incline,
   near the top of the coupon. Shift it a little each time, turn it to its
   other side, and after a few trials change tiles.
2. Wait 5 seconds after placing it, so every trial starts the same way.
3. Slowly raise the board from the end away from the pivot, about 1 mm a
   second, watching the tile.
4. As soon as the tile keeps sliding (not just a jolt that stops), hold still
   and read h to 0.5 mm.
5. If the tile tips over instead of sliding, discard the trial and lower the
   load.

Do 5 trials for each condition, then **turn the whole setup half around on
the table, pivot and rule included**, so the incline faces the other way, and
do 5 more.

## 4. Measure kinetic friction

1. Raise the board a little below the static h from the step above, so the
   tile does not slide by itself.
2. Place the tile at the top of the coupon and nudge it with a fingertip so
   it starts sliding slowly.
3. If it slides off the coupon without slowing down, lower h by 2 mm and try
   again; once it stops on the way, stop lowering.
4. Write down the last h at which it slid all the way off.

Do 5 trials each way.

## 5. Suggested conditions

| Pair | Coupon layer lines         | Load load_g                       | Kind            | Per direction |
| ---- | -------------------------- | --------------------------------- | --------------- | ------------- |
| A    | along, across              | 0                                 | static, kinetic | 5 each        |
| A    | whichever is closer to use | load cap plus weights, two totals | static          | 5 each        |
| B    | na                         | 0                                 | static, kinetic | 5 each        |
| C    | along, across              | 0                                 | static, kinetic | 5 each        |

The load shows whether friction changes with the normal force: under
Amontons' law μ stays the same, but polymers do not always follow it. Weigh
the load cap and weights together for the actual total. The heavier the load
and the higher its center of mass, the sooner the tile tips over before it
slides: with the weights at the height of the load cap's slot, a 50 g total
can only measure up to μ ≈ 0.59, 100 g about 0.54 and 200 g about 0.51. The
analysis script works out this limit from the load you enter and flags a μ
close to it.

## 6. Record and analyze

Enter each trial in a copy of `experiments/todo/friction/trials_template.csv`, one
row per trial:

| Column      | Contents                                                                          |
| ----------- | --------------------------------------------------------------------------------- |
| `pair`      | the pair, such as `jaw_pla_tile`, `tile_foam`, `tile_black_pla`                   |
| `face`      | the tile face touching: `side` or `back`                                          |
| `layers`    | the coupon's layer lines to the incline: `along`, `across`; `na` for the foam pad |
| `load_g`    | the load cap and weights together, `0` without the load cap                       |
| `kind`      | `static` or `kinetic`                                                             |
| `direction` | `fwd` or `rev`, before or after turning the setup around                          |
| `rise_mm`   | the h read                                                                        |
| `length_mm` | L                                                                                 |

```
uv run experiments/todo/friction/friction_from_angles.py my_trials.csv
```

For each group it prints the trials each way, the estimated table tilt, the
corrected mean angle, and μ's mean, standard deviation and standard error.
Within one session, the groups' table tilts should agree; a group far off
the others was measured inconsistently. A group measured in only one
direction gets no result.

## 7. Where the results go

Once measured, write the results here with the conditions they were measured
under (filament, print settings, face, layer direction, load range,
temperature and humidity), and let the build scripts write them into USD:

- Pair A replaces `JAW_FRICTION` in
  `assets/robots/so_follower/build_so_follower.py`: μs as `static`, μk as
  `dynamic`. It goes into the physics material of the jaws' collision shapes,
  `/so101/Physics/PhysicsMaterial_1`, which the wrist camera mount's
  collision shape is bound to as well.
- Newton (MuJoCo): the jaws' collision shapes have `priority 1`, so contact
  between a jaw and a tile uses only the jaw material's
  `physics:dynamicFriction`.
- PhysX: friction combines two materials by their average by default
  (`PxCombineMode::eAVERAGE`). The jaw material is set to `min`; when two
  materials' modes differ PhysX takes the higher mode, and `min` ranks above
  the tile's default `average`, so the effective friction between a jaw and
  a tile is the lower of the two. As long as the tile's own friction is not
  below the jaw's measured value, PhysX uses the jaw's, as MuJoCo does.
- Pair C replaces `PLA_FRICTION` in `scripts/lightbox/build_trays.py`, which
  both the trays and the rack use; they also hold literature values for now.
  The trays' and rack's collision shapes already have MuJoCo `priority` 1
  and PhysX `min`, so they use their own value against a tile.
- Pair B is the foam pad. The pad has no physics material yet and gets each
  simulator's default (1.0 in Newton, 0.5 in Isaac Lab), which disagree and
  have no basis; see
  [Friction in the simulators](../../../assets/objects/mahjong/README.md#friction-in-the-simulators).
  Once measured, the pad needs a material. MuJoCo takes the higher of two
  equal-priority values, so the tile's own 0.4 enters the combination, and
  the pad's value has to be set together with the tile's.

Source: [PhysX 5.6.1 `PxMaterial`](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_api_build/classPxMaterial.html),
reliability tier 1, official API documentation; caveat: the PhysX bundled
with Isaac Sim 6.1 may be a different version, and this default was not
checked there.

## Limits

- **The normal force is far below a real grasp's.** Here it is the tile's
  20 g plus the load, about 2 N at most; the jaws squeeze much harder. PLA's
  friction changes with load (the journal paper above sees it change between
  30 and 70 N), so read the loaded conditions' trend alongside.
- **The coupon is not the jaw itself.** The same filament, settings and face
  bring the surfaces close but not identical, and the jaws wear with use.
- **The tile's two layers count as one material**, so only the sides are
  measured, not the white and green layers apart.
- **Kinetic friction is approximated by the smallest angle at which the tile
  slides all the way off**, in 2 mm steps, so it reads a little above the
  true kinetic friction angle.

## Results

Not measured yet.
