# Mahjong rack

English | [繁體中文](README_zh_hant.md)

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

Dropped upright in v0's Newton check, its front bottom edge 1 mm above the floor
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
- _Why the policy slides tiles instead of pushing the row._ v0's first
  scripted policy held tiles by their 22 mm sides and, once both were in, pushed the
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
