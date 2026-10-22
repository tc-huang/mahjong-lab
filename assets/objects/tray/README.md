# Placement trays

English | [繁體中文](README_zh_hant.md)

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

**In v1.** The tray task uses `rect_5x3mm` alone, wrapped by
`scripts/mahjong/scene/tray.py` without the PLA physics material and fixed
in place; `tray_kinematic.usda` makes it a kinematic body for an env that
moves it per episode. Where it sits, what counts as placed and why tiles
sink on MuJoCo-Warp are in the
[tray task](../../../src/env/mahjong/docs/tray.md#the-tray).

The trays are static props, not rigid bodies, since v0's Newton loader
(`UsdPhysics.LoadUsdPhysicsFromRange` in USD 25.05) segfaulted
intermittently on a rigid body with this many colliders, even on a minimal
file of one rigid body with twelve cube colliders. The printed tray weighs
about 25 g on rubber feet, so fixing it in place is a fair approximation.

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
  perches on the rim, elevated and usually tilted, which a check of the
  tile's height and tilt catches.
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
