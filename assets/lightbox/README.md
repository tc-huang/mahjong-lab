# Light box scene

An SO-101 tabletop scene modeled on NVIDIA's
[Sim-to-Real-SO-101-Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop):
an open-front light box with a ceiling light, a black mat in front of the arm,
and an object on the mat. All three USD files are generated; edit
`scripts/build_lightbox.py` and rebuild instead of editing them.

![The light box on its stand, rendered with Blender Cycles](preview.jpg)

![SO-101 in the light box](preview_box.jpg)

![The foam pad and the mahjong tile](preview_pad.jpg)

| Tile-shaped tray                      | Round tray                            |
| ------------------------------------- | ------------------------------------- |
| ![Tile-shaped tray](preview_tray.jpg) | ![Round tray](preview_tray_round.jpg) |

```
uv run scripts/fetch_so_arm.py newton_robotstudio_so101   # once; the arm is not committed
uv run scripts/build_trays.py                             # tray STL and USD
uv run scripts/build_lightbox.py                          # rebuild the USD
blender --background --factory-startup --python scripts/render_lightbox_blender.py
bash docker/isaaclab-newton-cpu/lightbox_view.sh          # simulate and orbit on http://localhost:8080
```

To check the physics without a viewer, run `examples/lightbox_newton.py
--headless` in the `isaaclab3-newton-cpu:develop` image. It simulates 2 s with
Newton's MuJoCo solver and asserts that the arm holds its pose and the tile
stays on the pad, then drops the tile into each tray on and off target and
asserts the outcome of `tile_seated()`. Pass `--tray round_5mm` to the viewer
to show the round tray.

| File            | Contents                                                                                             |
| --------------- | ---------------------------------------------------------------------------------------------------- |
| `lightbox.usda` | five rigid white PP boards and the tube light                                                        |
| `foam_pad.usda` | an A4 (29.7 × 21 cm), 2 mm black foam sheet                                                          |
| `scene.usda`    | a stand, the box on it, the arm, the pad, one red dragon tile, and a tray                            |
| `preview.usda`  | `scene.usda` plus a second tile seated in the tray; the previews load it, training uses `scene.usda` |
| `tray_*.stl`    | printable trays, in millimeters                                                                      |
| `tray_*.usda`   | the same trays for simulation                                                                        |

Frame: `lightbox.usda` and `foam_pad.usda` have their origin at the center of
their underside; `scene.usda` has it on the floor under the center of the
stand. In all three, +z is up, +x runs from the open front toward the back
wall, and the long side is along y. In the scene the box floor is at
z = 0.605 m.

| Item      | Placement                                                                                                                                  | Physics                                  |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------- |
| Stand     | a 90 × 55 × 60 cm grey cube with the box's footprint                                                                                       | static                                   |
| Light box | on the stand; 90 (y) × 55 (x) × 61 (z) cm outside, 5 mm boards, open front                                                                 | static; no collider on the top           |
| SO-101    | middle of the open long edge, base plate's rear edge flush with it (the driver board mount overhangs 8.6 mm), facing +x                    | its own fixed joint and MuJoCo actuators |
| Foam pad  | landscape, centered on the arm, its near edge 5 mm beyond the tray even with the tray jittered toward it                                   | static                                   |
| Mahjong   | `assets/mahjong/red_zhong.usdc`, center of the pad, glyph reading from the arm                                                             | rigid body, box collider (see below)     |
| Tray      | 12 cm in front of the arm base, centered on it, square to the box with the pocket's long axis along x; variant set `tray` picks the pocket | static (see below)                       |

The arm's position is computed from the bounding box of its base link, so the
base plate rests on the box floor instead of sinking 2.4 mm into it.

## Materials and room light

The boards are rigid white polypropylene: `#F0F0ED`-ish diffuse, roughness 0.4
and IOR 1.49 in `UsdPreviewSurface`. The color and roughness are estimates, not
measurements; 1.49 is the usual refractive index quoted for PP.

`scene.usda` lights the room with `/Scene/RoomLight`, a uniform `DomeLight`
standing in for ceiling lights. There is no measurement yet, so it uses typical
indoor values: 500 lux on a horizontal surface (159 nits, since a uniform dome
of L nits gives pi \* L lux) at 4000 K. `customData["room_light"]` holds assumed
randomization bounds of 300 to 1000 lux and 2700 to 6500 K.

`scene.usda` also overrides the arm's eleven printed-part materials to Bambu
Lab PLA Basic Gold (10401), `#E4BD68`, leaving the STS3215 servos black. For
other PLA colors, run `uv run scripts/fetch_bambu_pla_colors.py`; it writes a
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

## Placement trays

`scripts/build_trays.py` makes two trays for training precise tile placement.
Both hold one flat, face-up tile in a straight-walled pocket with no lead-in
chamfer, so a tile let go off target perches on the rim, about 4 to 8 mm high,
instead of sliding in: success reflects where the policy let go.

| Variant                | Pocket                | Clearance per side               | Outer           | Mass (100 % infill) |
| ---------------------- | --------------------- | -------------------------------- | --------------- | ------------------- |
| `rect_5x3mm` (default) | 39 × 28 mm, 8 mm deep | 5 mm along the tile, 3 mm across | 55 × 48 × 11 mm | 24 g                |
| `round_5mm`            | Ø46.4 mm, 8 mm deep   | 5 mm beyond the tile's diagonal  | Ø62.4 × 11 mm   | 25 g                |

- The tile-shaped pocket is 28 mm wide, narrower than the tile's 29 mm length,
  so a tile turned 90 degrees cannot drop in; yaw is bounded to about 13
  degrees. The round pocket bounds position only.
- The tile-shaped tray has 14 mm finger reliefs in the middle of its long
  walls for a gripper that holds the tile across its 22 mm width. They stop
  4 mm above the pocket floor, so the fingertips must stay at least 4 mm up
  the tile, and a turned tile's corner lands on that ledge, tilted, instead of
  on the floor. The round pocket leaves room beside the tile's long sides.
- Both have an 8 mm rim around the pocket (4 mm behind the finger reliefs
  on the tile-shaped tray), a 1 mm chamfer on the outer top edge, a 0.4 mm edge break at the
  pocket rim, too small to guide a tile, and four Ø8 × 1 mm recesses
  underneath for silicone bumper feet.
- Print in Bambu Lab PLA Basic Black (10101), flat on the bed, 100 % infill for
  weight; no supports are needed. Rendering uses sRGB `#262626` with some gloss
  as an estimate, since Bambu's `#000000` swatch has no physical albedo.

**Success.** `tile_seated()` in `examples/lightbox_newton.py` reads the spec
from the tray's `customData["tile_tray"]`: all four bottom corners of the tile
inside the pocket outline, the tile center within 1 mm of the seated height,
and the tile within 5 degrees of flat. The headless check drops the tile 3 mm
above the rim of each tray:

| Drop                                          | `rect_5x3mm`                               | `round_5mm`    |
| --------------------------------------------- | ------------------------------------------ | -------------- |
| centered, 0.8 × clearance off, 10 degrees yaw | seated                                     | seated         |
| 20 mm across                                  | perched, +8 mm                             | perched, +8 mm |
| 35 or 90 degrees yaw                          | perched on a ledge or the rim, +4 to +5 mm | seated         |

**Placement and randomization.** With its gripper pointing down at table
height, the SO-101 reaches from about 0.07 m out to 0.30 to 0.34 m from its
base (MuJoCo sampling of the Menagerie model). The tray sits between the arm
and the pad, 0.12 m from the base, and the tile at the pad's center is about
0.27 m out; the pad's far half is beyond reach. `customData["tray_randomization"]`
on `/Scene/Tray` holds the bounds: x within 1 cm of the default, y from -0.08
to 0.08 m, and no rotation. The pad is placed from the longest tray variant
and the x bound, so no draw overlaps it. The reach check is kinematic only and
ignores collisions.

**Static tray.** The tray is a static prop, not a rigid body. With a rigid
body of this many colliders, `UsdPhysics.LoadUsdPhysicsFromRange` in the
image's USD 25.05, which Newton's `add_usd` calls, segfaulted intermittently,
even on a minimal file of one rigid body with twelve cube colliders. The
printed tray weighs about 25 g on rubber feet, so fixing it in place is a fair
approximation; randomize it by moving its transform.

## Simulator notes

- Load `scene.usda` into Newton after
  `SolverMuJoCo.register_custom_attributes(builder)` and with
  `schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()]`. Without
  them the arm's `MjcActuator` prims are dropped and the arm collapses.
- Under Newton's MuJoCo solver the tile's rounded convex-hull collider sank
  through box colliders, while XPBD held it. `scene.usda` therefore sets the
  tile's collision approximation to `boundingCube`, which is within the 1 mm
  corner radius of the tile. Board and pad colliders are `boundingCube` too,
  which is exact for them.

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

- No camera mount yet.
- Boards and the pad use local `UsdPreviewSurface` materials instead of remote
  MDL, so the files load offline, in Newton and in Blender.
- The workshop's thin RectLight strip is replaced by the tube above, its
  45.7 × 30.5 cm, 6 mm rubber mat by the A4 foam pad, and its randomized HDRI
  dome by a plain room dome.
