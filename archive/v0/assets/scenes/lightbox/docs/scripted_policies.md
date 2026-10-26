# Scripted policies

English | [繁體中文](scripted_policies_zh_hant.md) · [Light box scene](../README.md)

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
