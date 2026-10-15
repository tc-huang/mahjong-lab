# Zero-pose jig

English | [繁體中文](zero_pose_jig_zh_hant.md) · [SO follower](../README.md)

Two printed stands hold the arm, torque off, at the simulator's zero pose,
every joint at 0, for `scripts/real/so_follower_home.py` to set each
servo's homing offset at and centre each range on. They replace posing the arm by eye with a ruler and a level, which
moves with whoever holds the arm. The same stands fit the SO-100 and the
SO-101, with either fixed jaw or the camera insert.

```
uv run assets/robots/so_follower/fetch_so_arm.py        # includes the SO-100, for the check
uv run assets/robots/so_follower/build_so_follower.py
uv run assets/robots/so_follower/build_zero_jig.py      # zero_jig_rear.stl, zero_jig_front.stl
uv run assets/robots/so_follower/check_zero_jig.py --render assets/robots/so_follower/media/zero_jig.jpg
```

![The SO-100 at its zero pose on the two stands, from the right and from the front right](../media/zero_jig.jpg)

![The stands alone, and sections through the pads on the arm as built here and on the SO-101's own fixed jaw](../media/zero_jig_detail.jpg)

## What it touches

| Pad | Sets                       | Touches                                                                         | Held by                              |
| --- | -------------------------- | ------------------------------------------------------------------------------- | ------------------------------------ |
| A   | `shoulder_pan`             | the upper 14 mm of the `shoulder_lift` servo's front face                       | turning the shoulder by hand onto it |
| B   | `shoulder_lift`            | the elbow servo's bottom face, 21 to 38 mm in front of the `shoulder_lift` axis | the arm leaning forward              |
| C   | `elbow_flex`               | the `wrist_flex` servo's bottom face                                            | the forearm's weight                 |
| D   | `wrist_flex`, `wrist_roll` | the gripper servo's bottom end, through the hole in the fixed jaw's floor       | the gripper's weight                 |

| Stand | Carries | Placed by                                                              | Size, mm       | Volume  |
| ----- | ------- | ---------------------------------------------------------------------- | -------------- | ------- |
| rear  | A, B    | the back edge of its base plate against the fronts of the base's lobes | 74 × 80 × 219  | 102 cm³ |
| front | C, D    | its stem in the fixed jaw's hole                                       | 166 × 80 × 224 | 166 cm³ |

`gripper` needs no pad: the moving jaw is on top, so gravity closes it, the
pose `so_follower_home.py` expects.

- _Only the servo cases and the base._ The links differ between the two
  generations, and so do the fixed jaws; the STS3215s do not. At the zero
  pose `check_zero_jig.py` finds each face the jig touches within 0.2 mm on
  the SO-100 and the SO-101, and the bases' bottom 8 mm the same, the lobes'
  fronts at 25.80 mm on both. The `wrist_roll` servo is the exception, 24 mm
  and 10° apart, so pad D sets `wrist_flex` and `wrist_roll` together from
  the gripper servo, the next one out. The rear base plate only rests
  against the lobes' fronts; it does not wrap the base.
- _Not the connector faces._ An STS3215's two connectors are on the face
  opposite the horn (SpotPear's photos), which faces left on the shoulder,
  elbow and wrist servos and right on the gripper's; the cables run along
  the arm's left side and the links' tops (The Robot Studio's photo of the
  SO-100). No model draws them. Pads A and C stop 4 mm short of the left
  face, and the stands stay in the arm's centre plane, below it.
- _Gravity, then a light hand._ With the torque off, each of
  `shoulder_lift`, `elbow_flex` and `wrist_flex` falls forward at the zero
  pose, so pads B, C and D face up and carry the arm. A flat face turning
  about an axis that lies parallel to its pad meets the pad all over at
  once, at the angle the pad is drawn for, so the arm stops exactly there.
  Pad D stands on both sides of the `wrist_roll` axis, so it stops
  `wrist_roll` either way. The weight is small, though: from the arm's
  masses `check_zero_jig.py` finds 0.64 N on pad B, 1.16 N on C and 1.69 N
  on D, gravity torques of 0.019, 0.155 and 0.143 N m, and a gearbox turned
  from outside may hold more than that. So press each link lightly down
  onto its pad rather than wait for it to settle.
- _Loads that press the stands down._ Every pad but A takes weight
  vertically, so no post needs bracing. A first design had pad B in front of
  the elbow servo, where the arm pushed the rear stand away from the base.
  Pad A pushes the rear stand forward, and nothing holds it back but a hand:
  with the arm on it, about 0.4 N slides it or tips it.
- _Pad A on the nearer face._ A gap at pad A is closed by `shoulder_pan`
  turning, 0.5° for 0.1 mm, while a face standing out only pushes the rear
  stand forward. Pad A is therefore on the SO-101's face; the SO-100's, 0.2
  mm farther out, moves the rear stand forward by that, which no other pad
  feels.
- _Two stands, each on a plate._ Pads C and D face up, so only their
  height matters, and the stem in the hole places the front stand, pad C
  with it. Each stand stands on a 6 mm base plate, wide enough that it tilts
  over 10° before tipping, loaded by the arm or not: 13° and 25° for the
  rear, 12° and 33° for the front, by `check_zero_jig.py`, PLA at half
  density.
- _A stem with room._ The SO-101's hole is the smallest of the three,
  taking a 8.98 mm circle; the SO-100's and the insert's take about 13.6
  mm. The stem is 6.98 mm across, 1.0 mm off the SO-101's hole all round,
  for the stem and the jaw both being printed.
- _Printed upright, without supports._ Each stand prints as it stands: the
  pads' faces come out as tops or walls, and what overhangs slopes at 45° or
  more, which `check_zero_jig.py` checks. Pad A covers only the upper 14 mm
  of its face: the shoulder bracket comes to 3 mm below the face's free
  part, and the slope under pad A has to clear it.

## Using it

1. Print both in PLA, upright as they stand, without supports. Nothing is
   assembled.
2. Stand the base and the stands on one flat surface. Take the foam pad
   away; a 0.5 mm step under the front stand tilts the forearm 0.2°.
3. Start `scripts/real/so_follower_home.py` (ReachSingle step 4 in
   [`experiments/mahjong`](../../../../experiments/mahjong/README_zh_hant.md)).
   At "Hold the arm on the zero jig":
   1. slide the rear stand back until its base plate touches both lobes, and
      keep a hand on it;
   2. holding the arm up with the other hand, turn the shoulder until the
      `shoulder_lift` servo's front face just touches pad A, flat;
   3. lower the arm onto pad B;
   4. hold the gripper up, set the front stand under the arm, and lower the
      gripper so the stem goes up into the fixed jaw's hole and the forearm
      comes down on pad C;
   5. press the gripper, the forearm and the upper arm lightly onto pads D, C
      and B, and check that no pad shows light under its face, no cable is
      under a pad, the rear stand still touches the lobes, and the gripper
      is closed; then press Enter.
4. Lift the arm off, take the stands away, and go on with the script's
   direction and stop checks.

## Limits

- Not yet printed or tried on the real arm. The figures here are geometry.
- Print tolerance is left out by choice everywhere but the stem: the pads
  are drawn on the faces. What a height error costs, per 0.1 mm: 0.2° of
  `shoulder_lift` (pad B is 29 mm from its axis), 0.04° of `elbow_flex`,
  0.07° of `wrist_flex`, 0.25° of `shoulder_pan` across pad A's 23 mm, and
  0.8° of `wrist_roll` across the stem's 7 mm, the weakest. The `gripper_cam`
  overlay of ReachSingle step 15 shows a `wrist_roll` error as a tilted
  view.
- The models draw no cables; one routed under a pad lifts it.
