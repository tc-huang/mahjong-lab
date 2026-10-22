# SO follower, 12 V, Vinmooog wrist webcam

English | [繁體中文](README_zh_hant.md)

The real arm is an SO-100 follower with 12 V STS3215 servos and a Vinmooog
1080p webcam on The Robot Studio's wrist mount for it.
`so_follower_12v_vinmooog.usda` simulates it on newton-assets' SO-101 USD,
and every light box scene from `archive/v0/scripts/lightbox/build_lightbox.py` uses it.

The directory is named after LeRobot's `so_follower`, the one robot class
behind both the `so100_follower` and `so101_follower` types. The file name
gives the variant: the servo version and the wrist camera. The two
generations share the follower's kinematics, while the servo parameters
follow the servo version; see [SO-100 and SO-101](docs/models_and_sources.md#so-100-and-so-101).

```
uv run assets/robots/so_follower/fetch_so_arm.py        # the upstream inputs, ~10 MB
uv run assets/robots/so_follower/build_so_follower.py   # the generated files below
uv run assets/robots/so_follower/check_so_follower.py   # re-measure the inputs, check the fit
```

Run the first two before loading any scene: the arm references the fetched
`so101.usda`, and the mount's mesh is built, not committed.

The scripts that build and check the arm sit next to it, and run with uv from
the repository root, as `uv run assets/robots/so_follower/<name>.py`:

| Script                 | Does                                                                         |
| ---------------------- | ---------------------------------------------------------------------------- |
| `fetch_so_arm.py`      | fetches the pinned upstream inputs into `assets/robots/so_follower/upstream` |
| `build_so_follower.py` | builds the arm with its 12 V servos and the Vinmooog wrist webcam            |
| `check_so_follower.py` | re-measures the upstream meshes and checks how the mount and webcam fit      |
| `fit_wrist_camera.py`  | fits the mount's turn and the optics' tilt to a frame of the real webcam     |
| `build_zero_jig.py`    | builds the zero-pose jig's two stands, for calibrating the real arm          |
| `check_zero_jig.py`    | checks the zero-pose jig on the SO-100 and the SO-101                        |
| `check_joint_stops.py` | finds the joints' hard stops on the meshes and checks the joint ranges       |

| File                                      | Contents                                                                                     | Tracked |
| ----------------------------------------- | -------------------------------------------------------------------------------------------- | ------- |
| `so_follower_12v_vinmooog.usda`           | the arm, generated; references `upstream/newton_robotstudio_so101/usd_structured/so101.usda` | yes     |
| `vinmooog_webcam.usda`                    | the webcam, generated                                                                        | yes     |
| `webcam_mount_wrist.usdc`                 | the upstream `Webcam_Mount_Wrist.stl` in meters, in its STL frame, generated                 | no      |
| `zero_jig_rear.stl`, `zero_jig_front.stl` | the [zero-pose jig](docs/zero_pose_jig.md)'s stands, generated                               | no      |
| `upstream/sources.toml`                   | the upstream inputs, pinned to exact commits                                                 | yes     |
| `upstream/<name>/`                        | the fetched inputs                                                                           | no      |

The fetched files are not committed: most meshes are over the 1 MiB
`check-added-large-files` limit. `assets/robots/so_follower/fetch_so_arm.py` checks every file
against the git blob SHA-1 in the pinned commit and each Git LFS object
against the SHA-256 in its pointer, so every fetched file is byte-identical to
upstream. A directory is only re-downloaded when its entry in `sources.toml`
changes, or with `--force`. Each fetched directory also holds `.source.json`,
the entry it was fetched from.

## The model used here

`so_follower_12v_vinmooog.usda` references `newton_robotstudio_so101`'s
`usd_structured/so101.usda` and overrides it. It keeps that file's prim
paths, joint names, ranges and zero, links, collision shapes and MuJoCo
attributes, but not its masses.

### Why an SO-101 model

- **Only the SO-101 has a USD for Newton.** The light box runs on Isaac Lab
  with Newton and loads USD. newton-assets has `robotstudio_so101` and no
  SO-100, at the pinned commit and on `main` as of 2026-10-01. The SO-100
  models are `so100.urdf`, which has no actuators, and Menagerie's
  `trs_so_arm100` MJCF; none of the sources in
  [Models available](docs/models_and_sources.md#models-available) converts either to USD.
- **The scene follows NVIDIA's SO-101 workshop.** The light box is modeled
  on [Sim-to-Real-SO-101-Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop)'s
  scene; see [`archive/v0/assets/scenes/lightbox`](../../../archive/v0/assets/scenes/lightbox/README.md).
- **It matches LeRobot's interface.** LeRobot 0.6.1 drives the SO-100 and
  the SO-101 with one `SOFollower` class, whose motors are `shoulder_pan` …
  `gripper`, and with `use_degrees` puts 0 degrees at the middle of each
  calibrated range. The SO-101 model has the same joint names and puts each
  joint's zero at the middle of its range, so `src/data/sim_to_lerobot.py`
  converts recorded joints by unit alone. `so100.urdf` has the names but its
  zero is the old calibration's; `trs_so_arm100` has neither.

What the substitution leaves out, from [SO-100 and SO-101](docs/models_and_sources.md#so-100-and-so-101):
`so100.urdf`'s heavier links (0.608 kg against 0.485 kg) and its different
joint ranges.

### What changed, and why

- **The wrist camera.** Under `gripper`, the `camera_mount` body's Menagerie
  mesh and its two box colliders are deactivated; it gets The Robot Studio's
  Vinmooog mount, the webcam, four box colliders set up like `so101.usda`'s
  gripper colliders, and their mass. It stays fixed to `gripper`. Why: the
  real arm carries this webcam on this mount, not Menagerie's camera mount,
  so a policy trained in simulation sees what it will see on hardware. See
  [Wrist camera](docs/wrist_camera.md).
- **The fixed jaw.** `wrist_roll_follower_so101_v1`'s mesh is deactivated and
  the SO-100's `Updated_Wrist_Camera_Insert.stl` is drawn in its place, as
  `wrist_camera_insert`, with the same material. Why: the owner's arm has the
  insert, which carries the mount's nut. Its STL shares the SO-101 jaw's
  frame and the two differ only below the fingers, at z < 40 mm, so the
  SO-101 jaw's colliders stay.
- **The servo parameters** of the six actuators and their joints. Why: the
  real servos are the 12 V STS3215 run at LeRobot's P 16, and `so101.usda`'s
  kp 998.22 was computed from a datasheet, not measured; these come from
  BAM's fit to recordings of the 12 V servo. See [Servos](docs/physical_model.md#servos).
- **The masses** of every link, with their centers of mass and inertia.
  Why: `so101.usda`'s are estimates of unknown origin, and the assembled arm
  weighs about 1 kg; these are built from the meshes, the filament's density,
  the owner's 50 % infill and 55 g a servo. See [Masses](docs/physical_model.md#masses).
- **The arm joints' ranges**, and their actuators' `ctrlRange`, to ±100°,
  ±100°, ±90°, ±95° and ±150° from `shoulder_pan` to `wrist_roll`. Why: the
  real arm's calibration is centred on the zero pose and its servos stop at
  the same ranges, which stay inside the SO-100's and the SO-101's hard
  stops; `so101.usda`'s `elbow_flex` went past the forearm meeting the upper
  arm, and `elbow_flex` reaches the owner's rest pose at 90°. See
  [Joint ranges](docs/physical_model.md#joint-ranges).
- **The color** of the eleven printed parts' materials, to Bambu Lab PLA
  Basic Gold (10401), `#E4BD68`; the STS3215 servos stay black. Why: the
  real arm is printed in it, and every scene then shows the same arm.
- **A `simulator` variant set** on `/so101`. `newton`, the default, keeps
  `so101.usda`'s MuJoCo actuators and its fixed joint to the world, for
  Newton loading the arm as it is. `isaaclab` deactivates the six
  `MjcActuator`s under `/so101/Physics` and
  `/so101/Geometry/base/PhysicsFixedJoint`: Isaac Lab drives the joints with
  its own PD actuators, under PhysX and Newton alike, and places the arm per
  environment and fixes the root itself (`fix_root_link`). The colliders'
  physics materials, also under `/so101/Physics`, stay, so both simulators
  get the same friction.
  `archive/v0/src/env/lightbox/isaaclab/env_cfg.py` spawns it with
  `variants={"simulator": "isaaclab"}`. Why: one arm file for both
  simulators, with what differs between them in plain sight.
- **The jaws' friction**, static 0.25 and dynamic 0.2 in place of 1.0, with
  PhysX told to take the lesser of two materials'. Why: `so101.usda`'s 1.0
  has no stated source and is several times the published friction of
  printed PLA, and a simulator that holds a tile better than the arm teaches
  grasps the arm drops. See [Jaw friction](docs/physical_model.md#jaw-friction).

Not changed: the SO-101's links and collision shapes, and the gripper's
range.
`customData["sources"]`, `customData["servo"]` and `customData["masses"]` on
`/so101` and
`customData["webcam"]["source"]` on `/Webcam` name the inputs listed in
[Sources](docs/models_and_sources.md#sources).

## Documents

| Document                                                                | Contents                                                                                                                              |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| [Wrist camera](docs/wrist_camera.md)                                    | how the mount was placed on the wrist, and fitted to a frame of the real webcam                                                       |
| [Masses, servos, joint ranges and jaw friction](docs/physical_model.md) | the links' masses, the STS3215 servo model and its mapping onto MuJoCo, the joint ranges against the hard stops, and the jaw friction |
| [Zero-pose jig](docs/zero_pose_jig.md)                                  | the printed stands that hold the real arm at the simulated zero pose for calibration                                                  |
| [Models available and sources](docs/models_and_sources.md)              | the upstream SO-100 and SO-101 models compared, and every source with its version                                                     |

## License

Every upstream here is Apache-2.0. Each fetched directory contains the
upstream `LICENSE`: copied from the model folder for newton-assets, and from
the repository root for TheRobotStudio/SO-ARM100. This repository does not
redistribute the fetched files. If you commit or ship any of them, keep that
`LICENSE`, keep existing notices, and state your changes (Apache-2.0 section
4). Cite the hardware with the
[`CITATION.cff`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/CITATION.cff)
in TheRobotStudio/SO-ARM100.

The mount STL is fetched, not committed; `webcam_mount_wrist.usdc` is derived
from it (scaled to meters) and gitignored for the same reason. The webcam
model is drawn here; nothing from the listing is copied beyond the dimensions
and specifications above. `so_follower_12v_vinmooog.usda` only references and
overrides newton-assets' `so101.usda`.

The zero-pose jig is drawn here: it copies no geometry, only places its pads
on faces measured on the fetched models. The SO-100's files are fetched for
`check_zero_jig.py` and not committed; nothing from SpotPear's photos is
copied.

## Updating a pin

1. Pick the new upstream commit and read its changelog or commit history.
2. Replace `commit` in `upstream/sources.toml` with the full 40-character SHA.
3. Run `uv run assets/robots/so_follower/fetch_so_arm.py <name>`; it re-downloads only that
   directory.
4. Rebuild and re-check the arm with `assets/robots/so_follower/build_so_follower.py` and
   `assets/robots/so_follower/check_so_follower.py`, and re-check the [Notes](docs/models_and_sources.md#notes), since
   the ⚠ there describes the pinned commit.
