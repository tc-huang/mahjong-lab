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

| File                                   | Contents                                                                                             |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `lightbox.usda`                        | five rigid white PP boards and the tube light                                                        |
| `foam_pad.usda`                        | an A4 (29.7 × 21 cm), 2 mm black foam sheet                                                          |
| `scene.usda`                           | a stand, the box on it, the arm, the pad, one red dragon tile, a tray, and two cameras               |
| `preview.usda`                         | `scene.usda` plus a second tile seated in the tray; the previews load it, training uses `scene.usda` |
| `scene_stand.usda`                     | `scene.usda` without the tray, for standing the tile up; the pad stays where it is                   |
| `scene_hand.usda`                      | `scene_stand.usda` plus a green dragon, for standing both up side by side                            |
| `scene_rack_one.usda`                  | `scene_stand.usda` plus the mahjong rack, for setting the one tile in it against the stop            |
| `scene_rack.usda`                      | `scene_hand.usda` plus the mahjong rack, for setting both up in it as a hand                         |
| `scene_pick.usda`                      | the rack and five tiles on the pad, for setting the 2 of characters alone in the rack                |
| `scene_sequence.usda`                  | `scene_pick.usda`'s layout, for setting the 1, 2 and 3 of characters in the rack in that order       |
| `preview_rack.usda`                    | `scene_rack.usda` with both tiles in the rack, for the rack's previews                               |
| [`objects/tray/`](../../objects/tray/) | the printable trays (STL, in millimeters) and the same trays for simulation                          |
| [`objects/rack/`](../../objects/rack/) | the printable mahjong rack (STL, in millimeters) and the same rack for simulation                    |
| [`objects/c920/`](../../objects/c920/) | a Logitech C920 webcam, drawn by `scripts/lightbox/build_c920.py`, for the side camera               |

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

The arm is [`assets/robots/so_follower`](../../robots/so_follower/README.md): the SO-101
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
black; see [`assets/robots/so_follower`](../../robots/so_follower/README.md).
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

## Placement trays

`scripts/lightbox/build_trays.py` makes two trays for training precise tile placement.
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
- The masses, here and for the rack and the wrist camera mount, take PLA
  Basic's density of 1.24 g/cm³ by ISO 1183 (source: [Bambu Filament
  Technical Data Sheet V3.0, PLA
  Basic](https://cdn.shopify.com/s/files/1/0584/7236/6216/files/Bambu_PLA_Basic_Technical_Data_Sheet_bf3411ce-be39-4db7-9669-1b4671d2196b.pdf?v=1734060943),
  tier 2, vendor-published; caveat: a typical value for the material, so a
  print, with its voids, weighs a little less even at 100 % infill).

**Success.** `tile_seated()` in `src/env/lightbox/newton/scene.py` reads the spec
from the tray's `customData["tile_tray"]`: all four bottom corners of the tile
inside the pocket outline, the tile center within 1 mm of the seated height,
and the tile within 5 degrees of flat. The headless check drops the tile 3 mm
above the rim of each tray:

| Drop                                          | `rect_5x3mm`                         | `round_5mm` |
| --------------------------------------------- | ------------------------------------ | ----------- |
| centered, 0.8 × clearance off, 10 degrees yaw | seated                               | seated      |
| 20 mm across                                  | perched, +8 mm                       | tipped over |
| 35 or 90 degrees yaw                          | perched on a ledge or the rim, +6 mm | seated      |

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

**Design rationale.** The numbers above did not come out right on the first
pass; this is why they ended up where they are.

- _Two shapes, not one._ The tile-shaped pocket bounds both position and
  yaw; the round pocket bounds position only, since a tile can rest at any
  angle in it. Splitting them gives two separate precision signals instead
  of one conflated pass/fail. A single tray with both pockets was rejected:
  whichever pocket was not the target would sit in frame as a distractor
  with no task meaning.
- _No lead-in chamfer._ The task is meant to measure where the policy let
  go of the tile, not have the tray correct a near miss for it. A chamfered
  opening would let an off-target drop slide into the pocket and read as a
  success it was not. Straight walls make a miss visible instead: the tile
  perches on the rim, elevated and usually tilted, which `tile_seated()`
  catches on both the height and the tilt check.
- _Where 5 mm clearance comes from._ It targets the SO-101's open-loop
  placement error, not print tolerance. A single STS3215 servo's backlash
  measures 0.62 degrees unloaded and 1.30 degrees loaded, 1.1 to 2.3 mm at
  a 100 mm lever. Source: [An open-source test stand for backlash
  measurement in low-cost UART servo
  motors](https://pmc.ncbi.nlm.nih.gov/articles/PMC13087586/), tier 1,
  peer-reviewed; caveat: a single-servo bench rig, not the assembled arm. A
  separate teardown measured 0.87 degree backlash and about ±0.3 mm
  same-direction repeatability at 100 mm. Source: [Testing of Feetech
  STS3215
  Servomotor](https://robonine.com/testing-of-feetech-sts3215-servomotor-backlash-repeatability-and-torque/),
  tier 3, vendor-adjacent teardown; caveat: one unit, no stated sample
  size. Summed in quadrature across the four joints that move the gripper
  and scaled to the roughly 0.30 m reach to the tray, the unloaded figure
  works out to about 5 mm and the loaded one to about 11 mm. 5 mm sits at
  the low end: a target a well-trained closed-loop policy should clear
  reliably, not a margin sized to make every attempt succeed. A 2.5 mm
  variant is the natural next difficulty step; the clearances are
  parameters in `scripts/lightbox/build_trays.py`, not baked into the mesh code.
- _Why the rectangular clearance is asymmetric (5 x 3 mm, not 5 x 5)._ The
  first version used 5 mm on both axes, an unbounded-looking 39 x 32 mm
  pocket. A yaw sweep in the simulator (drop the tile at 0 to 90 degrees,
  log where it came to rest) showed it still fit at 90 degrees: the tile's
  29 mm length is shorter than a 32 mm pocket, so the entire point of the
  tile shape, bounding orientation, silently failed for the largest
  misses. Narrowing the across-axis clearance to 3 mm makes the pocket
  28 mm wide, narrower than the tile is long, so a 90 degree tile
  physically cannot drop below the rim. The along-axis clearance stays at
  5 mm; only the axis that let orientation leak needed tightening.
- _Why the finger reliefs stop 4 mm above the floor, not at it._ The first
  version cut them full depth. A tile dropped at 30 to 45 degrees yaw
  could catch a corner in the widened relief opening and settle there at
  close to the seated height, which a height-only check would have called
  a success despite the obvious tilt. Stopping the reliefs 4 mm up leaves
  a ledge: a turned tile's corner now lands on the ledge, elevated, which
  the height check catches. The trade-off is that the fingertips must stay
  at least 4 mm up the tile when releasing it.
- _Why the rim ended up at 8 mm._ Bounded below by the finger relief,
  which needs a 4 mm wall left behind it, and above by keeping the tray
  meaningfully heavier than the tile so a stray gripper contact does
  not push it around before the rubber feet grip. 8 mm satisfies both
  without the bulk that made an earlier, wider-rimmed draft look oversized
  next to the tile. That was judged against a provisional 14 g tile; at the
  measured 20 g, the 24.5 g and 23.7 g trays are only about 1.2 times the
  tile, which the tray tasks have not been rerun against.

## Mahjong rack

`scripts/lightbox/build_rack.py` makes a rack that holds tiles standing in a row,
glyphs toward the arm, like a hand: a groove with a low front lip, a back
wall, a floor that slopes down toward the back, and an end stop on the arm's
left. It follows the large-tile racks sold for mahjong, a J-shaped channel
whose tiles lean back against a wall, but every dimension is sized for the
SO-101's gripper and reach rather than a player's fingers.

| Part      | Size                                                                                   |
| --------- | -------------------------------------------------------------------------------------- |
| Outer     | 28.9 × 141 × 14.8 mm, the stop 22 mm tall; 38 g at 100 % infill                        |
| Groove    | 21 mm across at the floor (the tile's 17 mm plus 2 mm each side), 136 mm long, 6 tiles |
| Floor     | slopes 10 degrees down toward the back wall; 3 mm thick at its lowest                  |
| Front lip | 5 mm above the floor, 3 mm thick at the top                                            |
| Back wall | 12 mm above the floor, 4 mm thick at the top, wedge-shaped                             |
| Lead-ins  | 1.5 mm, 45 degrees, at the inner top edge of the lip and the back wall                 |
| End stop  | 5 mm thick, closes the groove's +y end, the arm's left; the right end is open          |
| Feet      | four Ø8 × 1 mm recesses underneath for silicone bumpers                                |

The walls are perpendicular to the sloping floor, and the whole profile is
one extrusion, so it prints flat on its underside without supports. Print in
Bambu Lab PLA Basic Black (10101), like the trays. `customData["tile_rack"]`
on `/Rack` holds the groove's geometry in the rack frame (origin at the
center of the underside, +x from the lip toward the back wall, the stop at
+y): the floor's front foot, its slope and normal, and the stop face. Like
the trays, the rack is a static prop with box colliders; the floor and walls
are boxes turned 10 degrees about y, and each lead-in is a box turned a
further 45 degrees with one face on the chamfer. Their faces lie within
0.1 mm of the printed surfaces.

Dropped upright in the simulator, its front bottom edge 1 mm above the floor
anywhere from 3.5 mm in front of to 3.5 mm behind the intended spot, the tile
tipped back and came to rest on its bottom face every time, leaning 10.2
degrees, its center 0.1 mm off the seated height.

**Design rationale.** The reference is MakerWorld model 2670954, a large
tile mahjong rack (source: [MakerWorld](https://makerworld.com/zh/models/2670954-large-tile-mahjong-rack),
tier 4, a community model page; caveat: only its photos and auto-translated
description were read, and its files are under MakerWorld's Standard Digital
File License, so none were downloaded or copied). The photos show a floor,
a short front lip and a taller back wall leaning back; the rest follows from
the arm.

- _A groove, not a plain L._ An L, a floor and a back wall with no lip,
  locates a tile only once it slides down into the corner. That needs the
  floor steeper than the friction angle, about 27 degrees at the tiles'
  friction of 0.5, which would lay the tiles half down. At 10 degrees a tile
  let go a little forward of the corner simply stays there, and nothing
  keeps a tile slid along the row from wandering toward the arm. The lip
  and the wall bound the tile's feet to ±2 mm across, and the lead-ins widen
  what the groove catches to about ±3.5 mm.
- _Why the floor slopes._ In a flat groove an upright tile rocks onto the
  lip or the back wall, whichever it happens to lean toward, so its resting
  pose is not repeatable. Sloped 10 degrees, every tile set down upright
  tips back onto its bottom face and ends in the same pose, which also turns
  the glyphs a little up toward the cameras. More slope would push the top
  of the tile further back as it tips, 5 mm at 10 degrees, into the jaw
  behind it.
- _Shorter than the tile._ The gripper holds a tile by the top 7 mm of its
  29 mm and its fingertips reach 7 mm below that, 14 to 15 mm above the
  floor. The back wall stops at 12 mm and the lip at 5, so the fingers clear
  both with the tile down on the floor, and a tile in the rack can be
  grasped again the same way.
- _Low overall._ Near the base the top-down reach falls off with height. An
  IK probe with the fingers pointing down reached grasp points up to 50 to
  70 mm above the table at 9 to 12 cm from the `shoulder_pan` axis, where
  the rack is; carrying a tile in over the walls needs about 45 mm. Hence a
  3 mm floor and 14.8 mm overall: a rack raised on a base would run out of
  reach.
- _The stop, and its height._ Tiles slid left square up against it, one
  after the other. The first version made it as tall as the walls, 14.8
  mm, so that jaws holding a tile by its sides could pass over it; see below
  for why that grip was dropped. With the fingers on the tile's face and
  back, nothing passes over the stop, so it now stands 22 mm, well above
  where a tile pressed at its middle could roll over it. The right end stays
  open.
- _Why the policy slides tiles instead of pushing the row._ The first
  policy held tiles by their 22 mm sides and, once both were in, pushed the
  row left with the closed jaws' outer face low in the groove. It closed
  none of three rows: MuJoCo collides each jaw as its convex hull, which
  flares out about 20 degrees going up, so the push landed on the tiles' top
  edges, rolled them about 20 degrees, and drove the first one's top over
  the then 14.8 mm stop; they sprang back 2 to 3 mm apart. A jaw beside a
  tile also has to sit between it and its neighbour. Held by face and back,
  the fingers stay inside the tile's width, so each tile can go down next to
  its place and slide left, face to face, until it meets the stop or the
  tile before.
- _Six tiles, not a full hand._ A 16-tile Taiwanese hand is 35 cm long,
  beyond what the arm reaches top-down from one base. The groove length is
  `SLOTS` in `scripts/lightbox/build_rack.py`.
- _Clearance and lead-ins._ The trays leave out lead-ins on purpose, to
  measure where the policy let go. The rack is a fixture for building a
  hand, so it forgives a near miss instead: 2 mm a side plus 1.5 mm
  lead-ins.

## Cameras

`scene.usda` carries two cameras, both 640 × 480 like the
[workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop)'s task
environment (`task_env_cfg.py` at commit `ce807d9`): the arm's wrist webcam
and a Logitech C920 where the workshop's external camera is. Their parameters
are in `customData["camera"]`.

| Camera        | Prim                                         | Placement                                                                                                           | Horizontal FOV            |
| ------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| `gripper_cam` | under the arm's `camera_mount/webcam/optics` | the webcam's lens, (-0.005, 0.068, -0.026) m in the `gripper` link frame, 36.1 degrees off its axis toward the jaws | 41.25 degrees, calibrated |
| `side_cam`    | `/Scene/side_cam`                            | a C920 on an upright stand beside the pad's left edge, lens 0.30 m above the table, looking down 54 degrees         | 54.6 degrees, calibrated  |

- **Wrist camera.** The Vinmooog webcam, mounted upside down, so the jaws
  show at the bottom of the image; the real one's frames are turned 180
  degrees in software to match. The focal length, 3.6 mm, is the
  listing's; the aperture gives the field of view the real webcam was
  [calibrated](../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正) to at 640 × 480 on 2026-10-03, a focal length of
  850 px. Its distortion and its principal point, (373, 214), are not
  modelled. See [`assets/robots/so_follower`](../../robots/so_follower/README.md).
- **Side camera.** A Logitech C920. Logitech gives a 3.67 mm focal length
  and, at 1080p, a 70.42 by 43.3 degree field of view (source: [C920
  Technical Specifications](https://support.logi.com/hc/en-us/articles/360023307294-C920-Technical-Specifications),
  tier 2, vendor-published; caveat: stated for 1080p only). At 640 × 480
  the real camera, [calibrated](../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正) on 2026-10-03, has a focal length of
  620 px: 42.36 degrees high and 54.6 across, narrower than the 43.3 degree
  height first assumed from the 1080p figure. `C920_VERTICAL_FOV_DEG` in
  `scripts/lightbox/build_lightbox.py` holds it. Its distortion, up to about
  6 px at the image edges, and its principal point, (329, 245), are not
  modelled.
- **Side camera placement.** The owner's C920 stands on an upright stand
  on the box floor with its lens no more than 35 cm above the floor; the
  rest was chosen here, not measured. It stands beside the pad's left edge,
  0.22 m in front of and 0.24 m to the left of the `shoulder_pan` axis, its
  lens 30 cm above the floor, aimed at the table 0.22 m in front of that
  axis and 2 cm to its left, 54 degrees down. That is as close as a
  search over heights of 30 to 35 cm and positions left of the pad got
  while the pad, the tray and the rack all stayed at least 30 px inside the
  frame. A tile on the pad spans about 46 px; from the first pose, 0.39 m to
  the arm's left with the lens at 35 cm, it spanned 31 px, and rendered
  7, 8 and 9 of dots, bamboo and characters could be told apart by suit but
  hardly by rank. From here the ranks read too. The rack's tiles face the
  arm, so from the side only their edges show; read them with the wrist
  camera. The arm is mostly out of frame. Position and aim are offsets from
  where the `shoulder_pan` axis meets the table, in `SIDE_CAMERA`.
- **Side camera body.** `c920.usda` is drawn by `scripts/lightbox/build_c920.py`
  from Logitech's 94 × 29 × 24 mm and, for the rest, from Logitech's front
  product photo scaled to that width: two matte 18 mm end blocks where the
  real camera has a dotted grille, each with a blue stripe on its inner
  edge; a glossy middle with a 51 × 22 mm front panel; a lens of stepped
  rings; and the clip folded under the body as on a tripod, its tripod
  thread in the middle of its underside (`customData["webcam"]
["tripod_mount_m"]`). There is no lettering, grille holes or cable. A
  schematic stand of three grey boxes holds it: a 70 mm square, 6 mm base
  plate on the floor, 8.8 cm clear of the pad, a 15 mm square post, and a
  20 mm block under the clip at the tripod thread. The stand and a box
  around the camera, clip included, collide. In the four scripted policies'
  headless runs, 20 episodes each at seed 0, all passed and no contact
  touched the camera or the stand; a contact between the tile and the pad,
  logged the same way, showed the check sees contacts.
- **Setting the side camera up.** Measured in the real box: from its open
  front edge (the edge the arm's base plate is flush with), from its left
  inner wall (the arm's left, looking in from the front) and from its
  floor. The arm's `shoulder_pan` axis is on the box's center line, 6.1 cm
  behind the front edge. `scripts/lightbox/build_lightbox.py` writes these to
  `customData["camera"]["placement_in_box"]` on `side_cam`.

  | What              | Where                                                                                     |
  | ----------------- | ----------------------------------------------------------------------------------------- |
  | Post, center      | 28.1 cm behind the front edge, 17.4 cm from the left inner wall, standing upright         |
  | Base plate        | 70 mm square, centered on the post; its edges square to the box                           |
  | Lens, center      | 28.1 cm behind the front edge, 20.5 cm from the left inner wall, 30.0 cm above the floor  |
  | Heading           | square across the box toward the right wall; the camera's face parallel to the side walls |
  | Tilt              | 53.7 degrees down from level                                                              |
  | Roll              | none: the camera's long side level, parallel to the front edge                            |
  | Aim, on the floor | 28.1 cm behind the front edge, 42.5 cm from the left inner wall, 2 cm left of center      |

  The lens is 3.1 cm further from the wall than the post because the camera
  tips forward on its clip. To check the aim with the camera on, the middle of the
  image should fall 28.1 cm back from the front edge, just left of the box's
  center line.

- **Randomization.** The workshop's external camera's ±2 cm (±1 cm in z)
  and ±0.05 rad pose jitter, stored as `position_jitter_m` and
  `rotation_jitter_rad`. `env.lightbox.isaaclab.scripted --randomize camera`
  applies them to the reach tasks; the C920 body does not move with the
  camera, so a shift back into it goes forward instead (see
  [experiments/mahjong](../../../experiments/mahjong/v0_pipeline_zh_hant.md#domain-randomization選用reach-task)).

`Cameras` in `src/env/lightbox/newton/scene.py` renders color, depth and shape
index with Newton's ray-traced `SensorTiledCamera`, with a downward light
standing in for the tube and textures on. Both cameras take about 0.2 s per
frame on two CPU cores. Both viewers show the color images in the GUI and the
frustums in the scene, and refresh them twice per simulated second.

## Scripted pick-and-place policy

`src/env/lightbox/newton/pick_place.py` drops the tile at a random position and yaw
on the pad, then picks it up and seats it in the tray with a scripted policy.
The policy reads the tile and tray poses from the simulator and outputs the six
servo goal positions, in the order `shoulder_pan`, `shoulder_lift`,
`elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`.

1. Move in joint space to a ready pose above the pad, opening the gripper.
2. Move 4 cm above the tile, the gripper pointing straight down and its jaws
   across the tile's 22 mm width 5 mm above its center, then descend and
   close.
3. Lift, and read where the tile actually sits in the hand.
4. Carry it 2.5 cm above the pocket, turned so its long side lies along the
   pocket, lower it to 1.5 mm below the pocket floor, open the moving jaw by
   about 7 mm into the finger relief, and back out.

IK is damped least squares on the solver's MuJoCo model. Two limits of the
arm shape the script:

- Top-down grasps at tile height reach 0.25 m from the `shoulder_pan` axis,
  less with more hover height, because `wrist_flex` runs into its limit. The
  tile is therefore sampled only where the pad is within 0.24 m of that axis,
  about the pad's near half. The tray, 8 to 12 cm from the axis, needs the
  upper arm leaning back, so the hover over it is lower.
- Over the tray, the wrist camera mount hits the shoulder housing if it faces
  the base, so the policy picks the gripper yaw that turns it outward.

The arm's servos are the STS3215 at LeRobot's P 16 (see
`assets/robots/so_follower/README.md`, "Servos"): proportional only, kp
18.2 N m/rad, so they hold short of a goal by the load over kp and give way to
contact. Every scripted policy plans the joint positions it wants and sends
goals offset by `ServoFeedforward` (`scene.py`), the model's gravity torque and
back-EMF damping over kp, as it could on the real arm. That leaves the
friction, up to about 0.6 degrees a joint, and the contacts, and the place is
written for them:

- The tray's finger reliefs end at a ledge 4 mm above the pocket floor, so the
  fingertips must hold the tile higher than that. Grasped at its center, as
  first written, they held it 2.4 mm up: the jaws came down on the ledges and
  the tile hung 1.4 mm above the floor. Stiff servos had pushed it past them.
- The place aims 1.5 mm below the floor so that the servos press the tile
  onto it, whichever way their friction holds them.
- Opened by 3 mm, the jaws dragged the tile, turned in the pocket's
  clearance, and it stayed wedged between the fingertips as the soft arm gave
  way; 5 of 6 episodes carried it out of the tray. Opened by 7 mm (gripper
  goal 0.12 and 0.14 rad, 6 of 6 each; 0.13 is used) the fingertips clear it.
  Past about 0.15 rad the moving jaw would reach the relief's back wall.

`--headless` runs 20 episodes, also drawing the tray pose from
`tray_randomization`, and asserts a 90 % success rate:

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.pick_place --headless
```

With seeds 0 (20 episodes) and 1 (50) it seated 70 of 70 on `rect_5x3mm`,
and with seed 2, 20 of 20 on `round_5mm` (`--tray round_5mm`), in 7.3 to 9.2 s
of simulated time each. The tile ends within 1.9 mm of the pocket center along
the pocket and 2.9 mm across it: as the moving jaw opens, the tile follows it
sideways, and the 3 mm clearance takes that up. The viewer mode loops episodes
with the tray where `scene.usda` puts it.

## Standing the tile up

`scene_stand.usda` drops the tray; its layer's `customLayerData["tile_stand"]`
holds the task: stand the tile on its short end, glyph upright and facing the
arm, on the pad's center line 21 cm from the `shoulder_pan` axis, 2.2 cm short
of the pad's center. `src/env/lightbox/newton/stand_tile.py` drops the tile face up
at a random position and yaw on the pad's reachable part, as the
pick-and-place does, and stands it up with a scripted policy. `tile_standing()`
counts it standing when the glyph's up is within 10 degrees of vertical, the
face within 20 degrees of pointing at the `shoulder_pan` axis, the center
within 2 cm of the target and 2 mm of the standing height.

1. Grasp the tile top-down across its width, 7 mm toward the glyph's top from
   its center, with the jaws closing along the tile's +x, so that the
   gripper's camera-mount side ends up on top.
2. Carry it flat, as high as the arm reaches up to 9 cm above the pad, and lay
   it down at the target with the glyph's top pointing away from the arm.
3. Tip it up about its near bottom edge, which stays on the pad, until it
   leans 20 degrees away from the arm. If the tile pivoted in the jaws and
   leans more than 24 degrees, tip it on by the difference.
4. Part the jaws by about 3 mm, slowly, side the gripper 5 mm off the tile,
   and wait; the tile rocks back onto its end. Rise, turn the arm to its zero
   pose, and go home.

Why this way:

- With the fingers level, the arm cannot come within about 10 cm of the pad:
  `wrist_flex` runs into its limit. At the target the tipping solves down to a
  20 degree lean, and a tile standing on its end topples over only past about
  30 degrees, so at 20 degrees it rocks back upright once let go.
- The jaws hold the tile only near their tips. Turned over in the air, the
  tile slid about 7 mm down and out of them and sometimes fell; tipped up on
  the pad, its weight rests on its edge.
- Laid flat, the tile reaches 3 cm further out than where it will stand. At
  the pad's center that is out of the arm's top-down reach, hence the target
  2.2 cm nearer the arm.
- With five joints the gripper's axis stays in the arm's plane, which is 1.8
  cm to the side of the `shoulder_pan` axis, so only the glyph's up is aimed;
  the face points wherever that plane lets it, within a few degrees of the
  arm.
- Let go, the arm holds `elbow_flex` near its 85 degree limit. Backing out
  toward the arm from there would take it past the limit; held at the limit,
  the jaws knocked the tile over in 5 of 20 episodes, so the gripper only
  rises off the tile. Turning straight from there to the ready pose, the
  fingers swing down through the standing tile; toward the zero pose they
  swing out and up over it.

When the tile's +x points back at the arm, the wrist cannot roll far enough for
that grasp. The policy then picks the tile the other way round, turns it by the
first of 90, -90, 135, -135, 45 or -45 degrees that brings the grasp within
reach, puts it back, and grasps it again. A grasp is checked after lifting,
after laying down and after tipping up; a tile found out of the jaws is picked
up again where it lies.

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.stand_tile --headless
```

With seeds 0 (20 episodes) and 1 (50) it stood the tile up in 70 of 70, the
face within 7.7 degrees of the arm and the center within 5.2 mm of the
target, 3.7 and 3.2 mm in the medians; 12 episodes needed a turn first. With
the STS3215 servos and `ServoFeedforward` the script needed no change. Each
episode builds its own simulation, so a seed replays the same.

## A hand of two

`scene_hand.usda` is `scene_stand.usda` plus a green dragon,
`assets/objects/mahjong/tiles/dragon_green.usda`, at `/Scene/Mahjong2`. Its
`customLayerData["tile_hand"]` holds the task: stand both tiles in a row
centered on the stand target, like a hand, glyphs upright and facing the arm,
in `order` from the arm's left: red dragon, green dragon. `tiles_in_hand()` in
`src/env/lightbox/newton/hand.py` counts the row when both tiles stand as above, the
gap between their sides is at most 3 mm, their centers are at most 4 mm apart
toward the arm, their faces turn by at most 10 degrees from each other, and
the row's center is within 2 cm of the target.

Each episode drops both tiles face up at random, at least 4.5 cm apart and
outside a box 12 cm deep and 14 cm wide around the row: the open jaws reach
about 4 cm to the side, and a tile grasped nearer the row knocked over one
already standing.

1. Stand the green dragon up at the right half of the row, as in the single
   tile task.
2. Go back to a ready pose above the row, then stand the red dragon up 15 mm
   to the left of where the green dragon actually stands. The jaws hold a tile
   by the sides that face its neighbours, so it cannot go down against it,
   and after letting go the gripper sides off toward its fixed jaw, on the
   left.
3. Close the jaws and push the red dragon right with the fixed jaw's outer
   face, 6 mm above the pad so that it slides rather than tips, until it
   stops 0.5 mm short of the green dragon, in line with it.

Between the tiles and before the push, the arm returns to the ready pose by a
joint-space move. Heading straight on, the gripper turning back to point down
swept low and pushed lying tiles away. Cartesian moves also refuse IK steps
larger than 0.3 rad, which mean IK jumped to another branch of the arm, and
limit smaller ones to 0.1 rad per control step.

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.hand --headless
```

With seed 0 it built the hand in 20 of 20 episodes, and with seed 1 in 28 of 30. In those 48 the gap was 1.1 to 2.5 mm, the centers at most 3.2 mm apart
toward the arm, and the faces within 1.5 degrees of each other. The two
failures: a green dragon that fell out of the jaws, landed half tipped and was
picked up again in a pose the arm could not carry; and a red dragon that
toppled after a turn.

## A hand in the rack

`scene_rack.usda` is `scene_hand.usda` plus the rack at `/Scene/Rack`. Its
`customLayerData["tile_rack"]` holds the task: both tiles in the rack's
groove, glyphs facing the arm, in `order` from the arm's left, red dragon
then green dragon, the first against the stop and the next against it.
`tiles_in_rack()` in `src/env/lightbox/newton/rack.py` counts a tile in place when
it leans within 4 degrees of the floor's 10, its face turns at most 10
degrees from square to the rack, its center is within 1.5 mm of resting on
the floor and its feet are between the walls, and the row when the stop and
each tile are at most 2 mm from the next, measured by the tiles' centers.
Tiles are dropped as in the hand of two.

For each tile in `order`:

1. Stand it up at the stand target, as in the single tile task. If it has
   toppled by the time the arm is back at the ready pose, stand it up again.
2. Grasp it top-down by the top 7 mm of its face and back, the fixed jaw
   1 mm in front of the glyph, lift it, and turn it square to the rack.
3. Lower it upright into the groove, 4 mm right of its place and 1 mm above
   the floor, and slide it left at 1 cm/s until it meets the stop or the tile
   before, measured on the tiles' poses.
4. Open the jaws slowly; the moving jaw, behind the tile, backs away and the
   tile tips back onto the floor with it. Rise and return to the ready pose.

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.rack --headless
```

With seed 0 it set the hand up in 20 of 20 episodes, and with seed 1 in 30 of
30, in 40 to 62 simulated seconds. In all 50 the gaps were 0.1 to 0.4 mm,
the faces within 0.2 degrees of square and the lean within 0.2 degrees of the
floor's; each tile slid back against the back wall as it tipped. In one
episode the red dragon toppled after it was stood up and was stood up again.

## Picking tiles out of several

`scene_pick.usda` and `scene_sequence.usda` are the rack task with more tiles
on the pad than go into the rack: the rack, and under `/Scene/Tiles` the 1, 2
and 3 of characters (一萬, 二萬, 三萬), the 2 of dots (二筒) and the 2 of
bamboo (二索), from `assets/objects/mahjong/tiles`. The decoys share the
targets' suit or rank, so telling them apart takes reading both. Their
`customLayerData["tile_pick"]` and `["tile_sequence"]` are `tile_rack` plus
`tiles`, every tile on the pad, with `order` naming only the ones to set in
the rack, from the arm's left:

| Scene                 | `order`          | Stays on the pad       |
| --------------------- | ---------------- | ---------------------- |
| `scene_pick.usda`     | 二萬             | 一萬, 三萬, 二筒, 二索 |
| `scene_sequence.usda` | 一萬, 二萬, 三萬 | 二筒, 二索             |

`python -m env.lightbox.newton.rack --task pick` or `--task sequence` runs them. Each
episode drops all five tiles as in the hand of two, at least 4.5 cm apart and
clear of the stand target; the scripted policy is the rack task's, handed
only the tiles in `order`, since it reads the simulator's poses and not the
glyphs. An episode succeeds when `tiles_in_rack()` holds for the tiles in
`order` and no other tile's center has ended up above the groove.

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.rack --task sequence --headless
```

| Task       | Seed 0 (20) | Seed 1 (30) | Simulated time | Gaps          |
| ---------- | ----------- | ----------- | -------------- | ------------- |
| `pick`     | 19          | 30          | 21 to 29 s     | 0.2 to 0.3 mm |
| `sequence` | 18          | 28          | 60 to 83 s     | 0.0 to 0.7 mm |

No tile left on the pad was knocked into the rack. All four failures came
from standing a tile up, not from the other tiles:

- Three times, backing out after standing a tile up left the gripper on the
  tile, and the move back to the ready pose dragged it over: in seed 0
  episode 6 of both tasks the 二萬 fell face down, which the stand-up cannot
  pick up again, and in `sequence` seed 0 episode 15 and seed 1 episode 9
  the tile was lifted out of reach.
- Once, in `sequence` seed 1 episode 24, backing out from the third tile
  swung the arm back, `shoulder_lift` from 19 to -100 degrees while the
  gripper moved 4 cm, and the fingers knocked the 二萬, already in the second
  slot, forward onto the lip. Backing out holds only the jaws' axis where
  the wrist is at its limit, which leaves the pitch free; in the rack task
  the second slot is never filled while a tile is stood up.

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
  | the jaws              | 0.2                      | 0.25 / 0.2              | published dry PLA friction; see [Jaw friction](../../robots/so_follower/README.md#jaw-friction)                                                                                                                                                                                                                                                                                     |
  | a tray, the rack      | 0.2                      | 0.25 / 0.2              | the same coefficients, `PLA_FRICTION` in `scripts/lightbox/build_trays.py`, on a material that `bind_pla_physics` binds to every tray and rack collider, with MuJoCo `priority` 1 and PhysX's `min` combine mode as the jaws have; without them the tile's own friction, the larger, would win                                                                                      |
  | another tile          | 0.4                      | 0.5 / 0.4               | the tile's own, provisional (`assets/objects/mahjong`)                                                                                                                                                                                                                                                                                                                              |
  | the foam pad, a board | 1.0                      | 0.5 / 0.45              | none: the pad and the light box have no physics material, so Newton takes its `ShapeConfig` default of 1.0 and Isaac Lab its default material of 0.5 / 0.5, averaged with the tile's. The PhysX column follows from those defaults; PhysX has not run. No published value fits: EVA foam's friction varies widely with porosity and load, and none found was against a plastic tile |

  The pad's is the one contact left on simulator defaults, and the two
  simulators disagree on it. Measure it with pair B of the tilt test in
  [`experiments/friction`](../../../experiments/friction/README_zh_hant.md),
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
