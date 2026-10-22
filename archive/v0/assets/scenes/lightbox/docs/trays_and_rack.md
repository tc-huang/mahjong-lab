# Placement trays and the mahjong rack

English | [繁體中文](trays_and_rack_zh_hant.md) · [Light box scene](../README.md)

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
