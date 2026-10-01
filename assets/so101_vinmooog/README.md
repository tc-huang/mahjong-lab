# SO-101 with a Vinmooog wrist webcam

English | [繁體中文](README_zh_hant.md)

The SO-101 as it is set up here: newton-assets' `so101.usda` with
Menagerie's camera mount swapped for The Robot Studio's
[Vinmooog webcam wrist mount](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam)
and a Vinmooog 1080p webcam in it, clip stand taken off, upside down.
`scripts/build_lightbox.py` uses it for every light box scene.

```
uv run scripts/fetch_so_arm.py newton_robotstudio_so101 therobotstudio_wrist_cam_vinmooog
uv run scripts/build_so101_vinmooog.py   # the three files below
uv run scripts/check_so101_vinmooog.py   # re-measure the inputs, check the fit
```

| File                      | Contents                                                                                   | Tracked                  |
| ------------------------- | ------------------------------------------------------------------------------------------ | ------------------------ |
| `so101_vinmooog.usda`     | the arm; references `../so_arm/newton_robotstudio_so101/usd_structured/so101.usda`         | yes                      |
| `webcam.usda`             | the webcam, drawn in `scripts/build_so101_vinmooog.py`                                     | yes                      |
| `webcam_mount_wrist.usdc` | the upstream `Webcam_Mount_Wrist.stl` in meters, in its STL frame, converted by the script | no, like `assets/so_arm` |

The arm keeps the prim paths, joints and actuators of `so101.usda`. Two things
change. The `camera_mount` body under `gripper`: its Menagerie mesh and its two
box colliders are deactivated, and it gets the mount, the webcam, four box
colliders set up like `so101.usda`'s gripper colliders, and their mass. It
stays fixed to `gripper`. And the servo parameters of the six actuators and
their joints, see [Servos](#servos). `customData["sources"]` and
`customData["servo"]` on `/so101` and `customData["webcam"]["source"]` on
`/Webcam` name the inputs below.

## How it was built

1. **Which parts.** Upstream's
   [README](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/README.md)
   lists two prints: `Updated_Wrist_Camera_Insert.stl`, an SO-100 fixed jaw
   with a nut slot, "not needed for SO-101", and `Webcam_Mount_Wrist.stl`,
   bolted to that nut with one M3 x 12 and holding the webcam with two
   M3 x 35. Only the mount goes on the arm; the insert is fetched to locate
   the nut.
2. **Where the tab bolts on.** The tab's flat face and hole were measured on
   the STL, and the nut pockets on the SO-101 fixed jaw
   (`wrist_roll_follower_so101_v1`, as `so101.usda` carries it) and on the
   SO-100 insert. The SO-101 part has two pockets in its outer face, at
   x = -5.0 and 3.1 mm; the insert has one, at x = -5.0. The two parts' STL
   frames line up in x, so the mount goes on the pocket at x = -5.0. The tab
   is then placed with its face flat on the fixed jaw's face and its hole on
   that pocket's axis.
3. **Which way round.** That leaves the turn about the bolt. Upstream's
   photos (`media/cam_mount1.jpg`, `cam_mount2.jpg`, on an SO-100) show the
   tab's round end toward the jaw tips and the arm running back toward the
   wrist, with the webcam hanging below the gripper servo; any other turn
   points the lens at the wrist or off to the side. This fixes the mount's
   frame; the matrix is in `frames()`.
4. **How the webcam sits.** The cradle's shape fixes it: the floor has a
   20 mm hole in line with the tab's hole, the walls taper from 27 mm apart
   at the floor to 25.4 mm at 20 mm up, and the M3 x 35 pair crosses 21.5 mm
   above the floor. The webcam lies face down with its lens bezel in the
   floor hole, its 26 mm height clamped between the walls, and its back
   under the bolts. The listing's 23 mm depth (lens included) splits as a
   3 mm bezel and a 20 mm body, which fits. The lens then looks 33.7 degrees
   off the gripper's axis toward the jaws.
5. **Upside down.** One cradle wall has a gap for the clip's neck, which sets
   the webcam's roll in upstream's build. Here the clip stand is off, and the
   webcam goes in turned 180 degrees about its lens, so the jaws show at the
   bottom of its image (the owner's setup).
6. **Into the simulation.** The mount and the webcam hang under
   `camera_mount`, which already has a fixed joint to `gripper`. Its mass
   is the printed mount at 100 % infill plus the webcam as a uniform box;
   its colliders are one box each for the webcam, the cradle, the tab and
   the arm between them.

`scripts/check_so101_vinmooog.py` redoes steps 2 and 4 from the fetched
meshes and fails if any constant in the build script is more than 0.01 mm
off. It also checks the built arm: the mount and the webcam do not cut into
the fixed jaw, the gripper servo or the moving jaw; the webcam presses 46
mm³ into the tapered walls (the clamp), and nothing else overlaps; both jaw
tips land in the bottom half of the webcam's image.

The light box scenes were checked with the new arm, still with Menagerie's
servo parameters: `env.lightbox.newton.scene --headless` passed (arm drift 0.33 mm,
`gripper_cam` sees both jaws), and each of the four scripted policies,
pick-and-place, standing the tile, the hand of two and the rack, passed 20 of
20 episodes at seed 0. With the 12 V servo parameters the arm sags and these
checks fail; see [Effect](#effect).

## Mount

These dimensions were measured on the STL:

| Feature      | Measured                                                                            |
| ------------ | ----------------------------------------------------------------------------------- |
| Tab          | 22 × 17 × 8 mm, face normal (0, 3, -2) / √13                                        |
| Bolt hole    | Ø3.4, 11 mm from the tab's round end, counterbored 3 mm deep for the head           |
| Cradle floor | 4 mm thick, a Ø20 hole for the lens, rounded underneath, in line with the bolt hole |
| Cradle walls | 27 mm apart at the floor, 25.4 mm at the webcam's back: they clamp its 26 mm        |
| M3 x 35 pair | along y through both walls, 21.5 mm above the floor, over the webcam's back         |

The mount is printed in Bambu Lab PLA Basic Black (10101), like the trays
and the rack, and rendered with their estimate, sRGB `#262626` with some
gloss; its material is `/so101/Looks/PLABlack`, outside `/so101/Materials`,
so the light box's gold override leaves it black. Mass is at 100 % infill
(1240 kg/m³), as the trays assume: 26.7 g.
The STL has one small unclosed hole; it is filled for the volume only.

## Webcam

No 3D model of the webcam was found; the only Vinmooog models on
Printables and in upstream are mounts for it. It is drawn here as a
70 × 26 mm stadium, 20 mm deep, with rounded front and back edges, a
Ø19 × 3 mm lens bezel and Ø11 glass. There is no clip stand, no neck and
no USB cable.

`webcam.usda`'s frame is the camera's as USD has it: origin at the front of the
lens, looking down -z, +y up in the image. `gripper_cam` in the light box
scenes sits at its origin.

| Spec            | Value                  | Source                                                                   |
| --------------- | ---------------------- | ------------------------------------------------------------------------ |
| Body            | 70 × 26 × 23 mm        | listing drawing, 23 mm including the lens                                |
| Bezel           | Ø19 × 3 mm             | estimate from the drawing, checked against the cradle                    |
| Resolution      | 1920 × 1080, 30 fps    | listing                                                                  |
| Focal length    | 3.6 mm                 | listing                                                                  |
| Sensor          | not published          |                                                                          |
| USD aperture    | 4.32 × 3.24 mm         | estimate: 3 µm pixels, 640 × 480 as a 4:3 center crop, 61.9 degrees HFOV |
| Mass            | 30 g                   | estimate, without the clip stand and cable                               |
| Lens in gripper | (-5.0, 68.5, -27.0) mm | computed                                                                 |

Calibrate the real camera (for example with OpenCV's checkerboard
calibration at 640 × 480) and weigh it without the stand, then update
`WEBCAM_CAMERA` and `WEBCAM_MASS` in the script; both are guesses.

## Servos

The six servos are Feetech STS3215, 12 V version, run by LeRobot 0.6.1's
`so_follower` at its defaults: position mode, P 16, I 0, D 32, and the
gripper's `Max_Torque_Limit` at 500 of 1000. `SERVO` and
`GRIPPER_TORQUE_FRACTION` in `scripts/build_so101_vinmooog.py` override the
actuators and joints of `so101.usda` with:

| Parameter          | Value           | Set on                       | Source                                                                        |
| ------------------ | --------------- | ---------------------------- | ----------------------------------------------------------------------------- |
| kp                 | 16.94 N m/rad   | actuator `gainPrm`/`biasPrm` | BAM's 12 V m1 fit, exported by `bam.to_mujoco --kp 16 --vin 12`               |
| kv                 | 0               | actuator `biasPrm`           | `bam.to_mujoco` puts the back-EMF in the joint damping instead                |
| damping            | 1.259 N m s/rad | joint                        | the same export: viscous friction plus kt² / R                                |
| armature           | 0.0280 kg m²    | joint                        | the same export                                                               |
| frictionloss       | 0.200 N m       | joint                        | the same export                                                               |
| forcerange         | ±6.58 N m       | actuator, five arm joints    | the same export: 12 V × kt / R                                                |
| forcerange gripper | ±3.29 N m       | actuator `gripper`           | half of the above, as LeRobot's `Max_Torque_Limit` 500 of 1000 on the gripper |

`newton:damping` gets the damping per degree, as the converter wrote it; the
other `newton:` joint attributes get the same numbers as the `mjc:` ones.
`src/env/lightbox/isaaclab/env_cfg.py` uses the same numbers for Isaac Lab's PD drives.

Reproduce the export in a checkout of Rhoban/bam at PR #20's `ca3b3a3`:

```
python -m bam.to_mujoco --params bam/params/feetech_sts3215_12V/m1.json --kp 16 --vin 12
```

### Why these

- **Measured on the 12 V servo.** BAM (Rhoban, ICRA 2025) fits a servo model
  to pendulum recordings. PR #20 adds a fit of the STS3215 12 V from 97
  recordings (tip masses 0.21 to 0.61 kg, firmware P 4 to 32) and publishes
  the recordings. It is the only source found that measured the 12 V version.
- **m1.** It is the model `bam.to_mujoco` exports exactly; for the others it
  warns that they cannot be, since MuJoCo joints have only Coulomb and viscous
  friction.
- **P 16.** LeRobot's default. kp scales with P: at the servo's factory 32 it
  would be 33.9.
- **The same method as TheRobotStudio's original kp 17.8**, which came from
  BAM's 7.4 V fit (below), here with the 12 V fit and P 16.

### What was not used

| Values                                                                          | Where                                                                                             | Why not                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| kp 998.22, kv 2.731, forcerange 2.94                                            | `so101.usda` (from Menagerie), and TheRobotStudio's `so101_new_calib.xml` since its PR #141       | Computed, not measured. Gregory119's `calc_actuator_model.py` takes the ST-3215-C047 12 V datasheet's stall and no-load figures, sets the winding resistance to 1 Ω and takes the voltage as P volts per degree of error. BAM measured R = 4.06 Ω and a duty cycle of 0.166 × P per radian, about 0.035 × P volts per degree at 12 V. The script has P 12; 998.22 matches 16. Its author reports an RL sim-to-real transfer with it. |
| kp 17.8, kv 0, forcerange 3.35, damping 0.6, frictionloss 0.052, armature 0.028 | TheRobotStudio's `joints_properties.xml`, which says "Taken from" apirrone's Open_Duck_Playground | The 7.4 V servo. Open Duck Mini's `docs/sim2real.md` says its values are `bam.to_mujoco` of BAM's `feetech_sts3215_7_4V`. They are close to that export of BAM's current 7.4 V m1 at P 32: kp 18.1, damping 0.62, frictionloss 0.052, armature 0.026, forcerange 3.52.                                                                                                                                                               |
| kp 16.82, damping 1.268, frictionloss 0.149, armature 0.0234, forcerange 6.53   | BAM's 12 V m6, PR #20                                                                             | m6's friction depends on load, which the export drops, so it is not exact in MuJoCo.                                                                                                                                                                                                                                                                                                                                                 |
| an earlier 12 V m1 (kt 1.44, R 2.03)                                            | Rhoban/bam PR #5                                                                                  | One fit with no recordings to check it, and it disagrees with PR #20 (kt 2.23, R 4.06; maximum velocity 14.6 against 4.9 rad/s).                                                                                                                                                                                                                                                                                                     |

### Limits

- `bam.to_mujoco` is an approximation, and BAM marks it deprecated. A MuJoCo
  position actuator has no firmware rate limit (4.9 rad/s in this fit), no
  command delay (4 to 6 ms in the 12 V fits) and no saturating duty cycle.
- PR #20's m1 friction (0.19999) and position offset (−0.09999) sit at the
  fit's bounds of 0.2 and ±0.1. The friction is a lower limit; a refit with
  wider bounds may raise it.
- BAM records with D 0 (`bam/feetech/record.py` writes `D_Coefficient` 0);
  LeRobot runs D 32, which nothing here models.
- The fit is of someone else's servos; this arm's may differ.
- forcerange 6.58 N m is the model's 12 V × kt / R. It is above the C047
  datasheet's stall torque of 30 kg cm (2.94 N m), as quoted by
  `calc_actuator_model.py`.
- On the gripper only `Max_Torque_Limit` is modeled; LeRobot's
  `Protection_Current` 250 and `Overload_Torque` 25 % are not.
- Isaac Lab has no frictionloss: its joint friction is a unitless PhysX
  coefficient.

### Effect

Measured on 2026-10-01 in the `isaaclab3-newton-cpu:develop` image, with
`src/env/lightbox/newton/scene.py`'s scene. Newton's MuJoCo model gets every value
above. Holding the zero pose for 2 s, `shoulder_lift` sags 2.05°,
`elbow_flex` 1.69° and `wrist_flex` 0.38°, and the arm's bodies move up to
16.9 mm, where Menagerie's parameters gave 0.33 mm. That is above the 2 mm
limit of `env.lightbox.newton.scene --headless`. The scripted policies assume the
arm reaches its IK targets: pick-and-place and the rack each failed 5 of 5
episodes at seed 0. They need targets that make up for the sag before they
record data again.

## Sources

Read on 2026-09-30; the servo sources on 2026-10-01. Tiers: 1 is primary
(the files themselves), 2 is vendor- or maintainer-published, 4 is a
community contribution not reviewed upstream.

| Source                                                                                                                                                                                                                                                                                 | Version                 | Used for                                                                                                              | Tier | License    |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- | --------------------------------------------------------------------------------------------------------------------- | ---- | ---------- |
| [newton-assets `robotstudio_so101`](https://github.com/newton-physics/newton-assets/tree/a0547548eaa966c2f5478bee496c3cfba1fa98fc/robotstudio_so101) `usd_structured/so101.usda`                                                                                                       | commit `a054754`        | the arm, referenced; the fixed jaw mesh whose nut pockets were measured                                               | 1    | Apache-2.0 |
| [SO-ARM100 `Webcam_Mount_Wrist.stl`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/stl/Webcam_Mount_Wrist.stl)                                                                                    | commit `5f6d2b8`        | the mount's mesh, and every mount dimension above                                                                     | 1    | Apache-2.0 |
| [SO-ARM100 `Updated_Wrist_Camera_Insert.stl`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/stl/Updated_Wrist_Camera_Insert.stl)                                                                  | commit `5f6d2b8`        | which SO-101 nut pocket the mount bolts to; not used in the model                                                     | 1    | Apache-2.0 |
| [SO-ARM100 mount `README.md`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/README.md)                                                                                                            | commit `5f6d2b8`        | the fasteners, and that the insert is not needed on an SO-101                                                         | 1    | Apache-2.0 |
| SO-ARM100 [`media/cam_mount1.jpg`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/media/cam_mount1.jpg), [`cam_mount2.jpg`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/media/cam_mount2.jpg) | commit `5f6d2b8`        | the mount's turn about its bolt; caveat: they show an SO-100                                                          | 1    | Apache-2.0 |
| [Amazon listing B0BG1YJWFN](https://www.amazon.ca/dp/B0BG1YJWFN), product drawing and specifications                                                                                                                                                                                   | as served on 2026-09-30 | body size, f = 3.6 mm, 1920 × 1080; caveat: a marketplace listing, not a datasheet, sensor unstated                   | 2    | not copied |
| [Rhoban/bam PR #20](https://github.com/Rhoban/bam/pull/20) `bam/params/feetech_sts3215_12V/m1.json`                                                                                                                                                                                    | commit `ca3b3a3`, open  | the servo parameters; caveat: not merged, fit by a contributor                                                        | 4    | Apache-2.0 |
| [Rhoban/bam](https://github.com/Rhoban/bam) `bam/to_mujoco.py`, `bam/feetech/actuator.py`, `bam/feetech/record.py`                                                                                                                                                                     | commit `ca3b3a3`        | the export, run as above; that BAM records with D 0                                                                   | 1    | Apache-2.0 |
| [STS3215 12 V recordings](https://github.com/T-K-233/bam/releases/tag/sts3215-12v-bam-data-v1)                                                                                                                                                                                         | release `v1`            | what PR #20 was fit on; not used here                                                                                 | 4    | not stated |
| LeRobot `lerobot/robots/so_follower/so_follower.py`, `config_so_follower.py`                                                                                                                                                                                                           | 0.6.1, as installed     | P 16, I 0, D 32; the gripper's torque limit                                                                           | 1    | Apache-2.0 |
| [SO-ARM100 `joints_properties.xml`, `so101_new_calib.xml`](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Simulation/SO101), [PR #141](https://github.com/TheRobotStudio/SO-ARM100/pull/141)                                                | commit `5f6d2b8`        | the parameters not used, and where they came from                                                                     | 1    | Apache-2.0 |
| [Gregory119/RBE501-RL-arm-project](https://github.com/Gregory119/RBE501-RL-arm-project) `gymnasium_env/calc_actuator_model.py`                                                                                                                                                         | commit `58ae9dd`        | how kp 998.22 was computed                                                                                            | 4    | not stated |
| [Open Duck Mini `docs/sim2real.md`](https://github.com/apirrone/Open_Duck_Mini/blob/b23317a/docs/sim2real.md)                                                                                                                                                                          | commit `b23317a`        | that kp 17.8 is a BAM export of the 7.4 V servo                                                                       | 2    | Apache-2.0 |
| The owner of this repository                                                                                                                                                                                                                                                           |                         | the webcam's clip stand is off and it is mounted upside down; the mount is black PLA; the servos are the 12 V STS3215 |      |            |

The mount is the one upstream's README links for this webcam; the webcam
is the one it names. The listing's own "Size: 3.74 x 2.12 x 3.26 inches"
includes the clip stand and was not used.

## License

The mount STL comes from TheRobotStudio/SO-ARM100, Apache-2.0, and is fetched,
not committed; `webcam_mount_wrist.usdc` is derived from it (scaled to
meters) and gitignored for the same reason. The webcam model is drawn here;
nothing from the listing is copied beyond the dimensions and specifications
above. `so101_vinmooog.usda` only references and overrides newton-assets'
Apache-2.0 `so101.usda`; see `assets/so_arm/README.md`.
