# Light box scene

English | [繁體中文](README_zh_hant.md)

An SO-101 tabletop scene modeled on NVIDIA's
[Sim-to-Real-SO-101-Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop):
an open-front light box with a ceiling light, a black mat in front of the arm,
and an object on the mat. All three USD files are generated; edit
`scripts/lightbox/build_lightbox.py` and rebuild instead of editing them.

![The light box on its stand, rendered with Blender Cycles](preview.jpg)

![SO-101 in the light box](preview_box.jpg)

![The foam pad and the mahjong tile](preview_pad.jpg)

| Tile-shaped tray                      | Round tray                            |
| ------------------------------------- | ------------------------------------- |
| ![Tile-shaped tray](preview_tray.jpg) | ![Round tray](preview_tray_round.jpg) |

| Mahjong rack, a hand of two       | The rack's profile from its open end  |
| --------------------------------- | ------------------------------------- |
| ![Mahjong rack](preview_rack.jpg) | ![Rack profile](preview_rack_end.jpg) |

![Five tiles on the pad and the empty rack](preview_sequence.jpg)

```
uv run assets/robots/so_follower/fetch_so_arm.py newton_robotstudio_so101 therobotstudio_wrist_cam_vinmooog   # once; not committed
uv run assets/robots/so_follower/build_so_follower.py                    # the arm with its wrist webcam
uv run scripts/lightbox/build_c920.py                              # the side camera's body
uv run scripts/lightbox/build_trays.py                             # tray STL and USD
uv run scripts/lightbox/build_rack.py                              # rack STL and USD
uv run scripts/lightbox/build_lightbox.py                          # rebuild the USD
blender --background --factory-startup --python scripts/lightbox/render_lightbox_blender.py
bash scripts/newton/newton_view.sh lightbox                      # simulate and orbit on http://localhost:8080
bash scripts/newton/newton_view.sh pick_place                    # watch the scripted policy (see below)
bash scripts/newton/newton_view.sh stand_tile                    # watch the tile being stood up (see below)
bash scripts/newton/newton_view.sh hand                          # watch a hand of two being set up (see below)
bash scripts/newton/newton_view.sh rack --task rack_one          # watch one tile set in the rack
bash scripts/newton/newton_view.sh rack                          # watch a hand being set up in the rack (see below)
bash scripts/newton/newton_view.sh rack --task pick              # watch one tile picked out of five into the rack
bash scripts/newton/newton_view.sh rack --task sequence          # watch three of five set in the rack in order
```

To check the physics without a viewer, run
`python -m env.lightbox.newton.scene --headless` in the
`isaaclab3-newton-cpu:c9f9e22` image, with `PYTHONPATH` set to `src/`. It
simulates 2 s with Newton's MuJoCo solver and asserts that the arm holds its
pose, with goals offset by `ServoFeedforward`, and the tile stays on the pad, that both cameras render and see what they
should, then drops the tile into each tray on and off target and asserts the
outcome of `tile_seated()`. Pass `--tray round_5mm` to the viewer to show the
round tray.

| File                                                   | Contents                                                                                             |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| `lightbox.usda`                                        | five rigid white PP boards and the tube light                                                        |
| `foam_pad.usda`                                        | an A4 (29.7 × 21 cm), 2 mm black foam sheet                                                          |
| `scene.usda`                                           | a stand, the box on it, the arm, the pad, one red dragon tile, a tray, and two cameras               |
| `preview.usda`                                         | `scene.usda` plus a second tile seated in the tray; the previews load it, training uses `scene.usda` |
| `scene_stand.usda`                                     | `scene.usda` without the tray, for standing the tile up; the pad stays where it is                   |
| `scene_hand.usda`                                      | `scene_stand.usda` plus a green dragon, for standing both up side by side                            |
| `scene_rack_one.usda`                                  | `scene_stand.usda` plus the mahjong rack, for setting the one tile in it against the stop            |
| `scene_rack.usda`                                      | `scene_hand.usda` plus the mahjong rack, for setting both up in it as a hand                         |
| `scene_pick.usda`                                      | the rack and five tiles on the pad, for setting the 2 of characters alone in the rack                |
| `scene_sequence.usda`                                  | `scene_pick.usda`'s layout, for setting the 1, 2 and 3 of characters in the rack in that order       |
| `preview_rack.usda`                                    | `scene_rack.usda` with both tiles in the rack, for the rack's previews                               |
| [`objects/tray/`](../../../../../assets/objects/tray/) | the printable trays (STL, in millimeters) and the same trays for simulation                          |
| [`objects/rack/`](../../../../../assets/objects/rack/) | the printable mahjong rack (STL, in millimeters) and the same rack for simulation                    |
| [`objects/c920/`](../../../../../assets/objects/c920/) | a Logitech C920 webcam, drawn by `scripts/lightbox/build_c920.py`, for the side camera               |

Frame: `lightbox.usda` and `foam_pad.usda` have their origin at the center of
their underside; `scene.usda` has it on the floor under the center of the
stand. In all three, +z is up, +x runs from the open front toward the back
wall, and the long side is along y. In the scene the box floor is at
z = 0.605 m.

| Item      | Placement                                                                                                                                                                                                       | Physics                                  |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| Stand     | a 90 × 55 × 60 cm grey cube with the box's footprint                                                                                                                                                            | static                                   |
| Light box | on the stand; 90 (y) × 55 (x) × 61 (z) cm outside, 5 mm boards, open front                                                                                                                                      | static; no collider on the top           |
| SO-101    | middle of the open long edge, base plate's rear edge flush with it (the driver board mount overhangs 8.6 mm), facing +x                                                                                         | its own fixed joint and MuJoCo actuators |
| Foam pad  | landscape, centered on the arm, its near edge 5 mm beyond the tray even with the tray jittered toward it                                                                                                        | static                                   |
| Mahjong   | `assets/objects/mahjong/red_zhong.usdc`, center of the pad, glyph reading from the arm                                                                                                                          | rigid body, box collider (see below)     |
| Tray      | 12 cm in front of the arm base, centered on it, square to the box with the pocket's long axis along x; variant set `tray` picks the pocket                                                                      | static (see below)                       |
| Rack      | `scene_rack_one.usda`, `scene_rack.usda`, `scene_pick.usda` and `scene_sequence.usda` only: centered on the arm, groove along y, its back 5 mm short of the pad's near edge, 9.4 to 12.2 cm from `shoulder_pan` | static                                   |

The arm's position is computed from the bounding box of its base link, so the
base plate rests on the box floor instead of sinking 2.4 mm into it.

The arm is [`assets/robots/so_follower`](../../../../../assets/robots/so_follower/README.md): the SO-101
model that stands for the real SO-100 here, with a Vinmooog webcam on The Robot Studio's wrist mount for
it instead of Menagerie's camera mount, and the STS3215 servos as LeRobot
runs them instead of Menagerie's stiff ones. The scripted policies below were
tuned on Menagerie's mount and servos. With the webcam, the STS3215 servos and
`ServoFeedforward`, pick-and-place and standing the tile pass as reported
below. At seed 0, `scripts/newton/benchmark_newton_tasks.sh` seated or set the tile
in 100 of 100 episodes for both trays, standing it up and the rack with the
red dragon alone (`--task rack_one`), and in 99 of 100 for the rack with both
dragons. In a check of 5 episodes, the hand of two passed 1, its gap 3.5 to
4.3 mm against the 3 mm limit. The other results reported for the hand, the
rack and picking out of several are from the stiff servos.

## Materials and room light

The boards are rigid white polypropylene: `#F0F0ED`-ish diffuse, roughness 0.4
and IOR 1.49 in `UsdPreviewSurface`. The color and roughness are estimates, not
measurements; 1.49 is the usual refractive index quoted for PP.

`scene.usda` lights the room with `/Scene/RoomLight`, a uniform `DomeLight`
standing in for ceiling lights. There is no measurement yet, so it uses typical
indoor values: 500 lux on a horizontal surface (159 nits, since a uniform dome
of L nits gives pi \* L lux) at 4000 K. `customData["room_light"]` holds assumed
randomization bounds of 300 to 1000 lux and 2700 to 6500 K.

The arm comes with its eleven printed parts in Bambu Lab PLA Basic Gold
(10401), `#E4BD68`, and the STS3215 servos and the black PLA webcam mount
black; see [`assets/robots/so_follower`](../../../../../assets/robots/so_follower/README.md).
For other PLA colors, run `uv run scripts/lightbox/fetch_bambu_pla_colors.py`; it writes a
gitignored table to `assets/filament/`, because the source ships with AGPL-3.0
Bambu Studio.

## Tube light

An Ulanzi UA20 air tube (L110) along the middle of the underside of the top.
The 90 cm tube spans the top; between the 5 mm side boards the model is 89 cm.
The upper half of the cylinder (`Housing`) is black and the lower half
(`Diffuser`) white. A `RectLight` the size of the diffuser, just below it and
facing down, does the lighting, since a RectLight emits from one side only. Its
intensity is in nits per the UsdLux spec.

| Spec          | Value                     | Source                                               |
| ------------- | ------------------------- | ---------------------------------------------------- |
| Length        | 90 cm                     | user; Ulanzi lists the UA20 as 3 ft                  |
| Diameter      | about 9 cm                | estimated from Ulanzi's product photo                |
| Illuminance   | 2820 lux at 0.5 m, 6500 K | user                                                 |
| CCT           | 2700 to 6500 K            | user and Ulanzi listing                              |
| Dimming       | 1 to 100 %                | UA12 reseller listing only; unconfirmed for the UA20 |
| CRI           | 95                        | reseller listing                                     |
| Power         | 20 W                      | Ulanzi listing                                       |
| USD intensity | 12796 nits                | fits 2820 lux at 0.5 m for a 90 × 9 cm emitter       |
| USD CCT       | 6500 K                    | default; the rated setting and the D65-nearest one   |

The spec is stored on the light prim as `customData["ulanzi_tube"]`
(`cct_range_k`, `dimming_range`, and so on) for domain randomization. Scale
`inputs:intensity` by the dimming fraction and set `inputs:colorTemperature`
within the CCT range; the output at other CCTs is not published.

## Documents

| Document                                                       | Contents                                                                                              |
| -------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| [Placement trays and the mahjong rack](docs/trays_and_rack.md) | the tile-shaped and round trays and the rack: their design, printing and placement                    |
| [Cameras](docs/cameras.md)                                     | the side and wrist cameras: calibration, placement and how to set up the real ones                    |
| [Scripted policies](docs/scripted_policies.md)                 | pick and place, standing a tile up, the two-tile hands, the rack, and picking one tile out of several |

## Simulator notes

- Load `scene.usda` into Newton after
  `SolverMuJoCo.register_custom_attributes(builder)` and with
  `schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()]`. Without
  them the arm's `MjcActuator` prims are dropped and the arm collapses.
- `/Scene/PhysicsScene` sets MuJoCo's elliptic friction cone and
  `impratio` 10, copied from `so101.usda`'s own physics scene, which the
  scene does not reference. With the defaults, a pyramidal cone and
  `impratio` 1, a held tile slid out of the gripper within a second.
- Under Newton's MuJoCo solver the tile's rounded convex-hull collider sank
  through box colliders, while XPBD held it. `scene.usda` therefore sets the
  tile's collision approximation to `boundingCube`, which is within the 1 mm
  corner radius of the tile. Board and pad colliders are `boundingCube` too,
  which is exact for them.
- Friction between the tile and what it touches. Newton's MuJoCo takes, of
  two geoms, the friction of the one with the higher `priority`, or the
  larger of the two at equal priority; PhysX averages the two materials
  unless a material asks for another combine mode.

  | Tile against          | Newton (MuJoCo), sliding | PhysX, static / dynamic | Where it comes from                                                                                                                                                                                                                                                                                                                                                                 |
  | --------------------- | ------------------------ | ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | the jaws              | 0.2                      | 0.25 / 0.2              | published dry PLA friction; see [Jaw friction](../../../../../assets/robots/so_follower/docs/physical_model.md#jaw-friction)                                                                                                                                                                                                                                                        |
  | a tray, the rack      | 0.2                      | 0.25 / 0.2              | the same coefficients, `PLA_FRICTION` in `scripts/lightbox/build_trays.py`, on a material that `bind_pla_physics` binds to every tray and rack collider, with MuJoCo `priority` 1 and PhysX's `min` combine mode as the jaws have; without them the tile's own friction, the larger, would win                                                                                      |
  | another tile          | 0.4                      | 0.5 / 0.4               | the tile's own, provisional (`assets/objects/mahjong`)                                                                                                                                                                                                                                                                                                                              |
  | the foam pad, a board | 1.0                      | 0.5 / 0.45              | none: the pad and the light box have no physics material, so Newton takes its `ShapeConfig` default of 1.0 and Isaac Lab its default material of 0.5 / 0.5, averaged with the tile's. The PhysX column follows from those defaults; PhysX has not run. No published value fits: EVA foam's friction varies widely with porosity and load, and none found was against a plastic tile |

  The pad's is the one contact left on simulator defaults, and the two
  simulators disagree on it. Measure it with pair B of the tilt test in
  [`experiments/todo/friction`](../../../../../experiments/todo/friction/README_zh_hant.md),
  which needs no printed props, and give the pad a material then.

## Previews and color

The `preview*.jpg` renders are the reference for color. Blender imports the
RectLight in physical units and the DomeLight's intensity as the world
strength; the script adds the dome's color temperature, which the importer
drops. The view transform is Standard, the camera is white-balanced to the
tube, and the exposure is metered on the tube's light at the box floor under
it. With the arm hidden, a `#E4BD68` test card there rendered as
`(225, 187, 106)`. Away from that spot the hue holds but brightness follows the
light: toward the tube ends and in the arm's shadow a card reads about 6 to 8 %
darker, and surfaces closer to the tube are brighter and can clip.

The viser preview is for orbiting and watching the simulation. Its three.js
canvas applies ACES tone mapping that viser does not expose, which desaturates
colors. Newton does not import lights or emissive materials, so the viewer
mirrors the tube with a three.js RectAreaLight, the room dome with an ambient
light at the same ratio to the tube, and redraws the diffuser as an emissive
glTF.

Differences from the workshop scene:

- `side_cam` is a C920 on a schematic upright stand, placed for this box,
  not where the workshop's mount holds its camera.
- Boards and the pad use local `UsdPreviewSurface` materials instead of remote
  MDL, so the files load offline, in Newton and in Blender.
- The workshop's thin RectLight strip is replaced by the tube above, its
  45.7 × 30.5 cm, 6 mm rubber mat by the A4 foam pad, and its randomized HDRI
  dome by a plain room dome.
