# Wrist camera

English | [繁體中文](wrist_camera_zh_hant.md) · [SO follower](../README.md)

## How the mount was placed

1. **Which parts.** Upstream's
   [README](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/README.md)
   lists two prints: `Updated_Wrist_Camera_Insert.stl`, an SO-100 fixed jaw
   with a nut slot, "not needed for SO-101", and `Webcam_Mount_Wrist.stl`,
   bolted to that nut with one M3 x 12 and holding the webcam with two
   M3 x 35. The owner's arm has both: the insert is its fixed jaw.
2. **Where the tab bolts on.** The tab's flat face and hole were measured on
   the STL, and the insert's one nut pocket, in its outer face at
   y = -24.00 mm, x = -5.0, z = 23.40. The insert's STL shares the frame of
   the SO-101 fixed jaw (`wrist_roll_follower_so101_v1`, whose face is at
   y = -24.22 with pockets at x = -5.0 and 3.1, z = 24.35). The tab is placed
   with its face flat on the insert's face and its hole on that pocket's
   axis.
3. **Which way round.** That leaves the turn about the bolt. Upstream's
   photos (`media/cam_mount1.jpg`, `cam_mount2.jpg`, on an SO-100) show the
   tab's round end toward the jaw tips and the arm running back toward the
   wrist, with the webcam hanging below the gripper servo; any other turn
   points the lens at the wrist or off to the side. That fixes the turn only
   roughly, so it was fitted on 2026-10-03 to the owner's `gripper_cam`:
   overlaid with `scripts/real/compare_camera.py`, the fixed jaw sat 35 to
   40 px right of the model's, and turning the mount -3.5 degrees about the
   bolt (`MOUNT_TURN_DEG`) lines the outlines up; each degree moves the jaw
   about 11 px. A refit after the bolt was tightened kept it; see
   [Fitting the mount to the real webcam](#fitting-the-mount-to-the-real-webcam).
   The matrix is in `frames()`.
4. **How the webcam sits.** The cradle's shape fixes it (see
   [Mount](#mount)): the webcam lies face down with its lens bezel in the
   floor's hole, its 26 mm height clamped between the tapered walls, and its
   back under the M3 x 35 pair. The listing's 23 mm depth (lens included)
   splits as a 3 mm bezel and a 20 mm body, which fits. The same refit put
   the jaws 25 to 30 px low in the image: the optics look 2.25 degrees off
   the body, about the image's x through the lens (`OPTICS_TILT_DEG`).
   Tilting the body that much would cut it into the cradle, so only the
   camera frame, `camera_mount/webcam/optics`, carries it. The lens then
   looks 36.1 degrees off the gripper's axis toward the jaws.
5. **Upside down.** One cradle wall has a gap for the clip's neck, which sets
   the webcam's roll in upstream's build. Here the clip stand is off, and the
   model has the webcam turned 180 degrees about its lens, so the jaws show at
   the bottom of its image. The owner's webcam gives its image the other way
   up, jaws at the top, so its frames are turned 180 degrees in software to
   match: `rotation: 180` in LeRobot's camera config, `--rotate-180` in
   `scripts/real/compare_camera.py`. Its intrinsics stay those of the
   unrotated frames.
6. **Into the simulation.** The mount and the webcam hang under
   `camera_mount`, which already has a fixed joint to `gripper`. Its mass
   is the printed mount at the arm's 50 % infill (see [Masses](../docs/physical_model.md#masses))
   plus the webcam as a uniform box;
   its colliders are one box each for the webcam, the cradle, the tab and
   the arm between them.

`assets/robots/so_follower/check_so_follower.py` redoes steps 2 and 4 from the fetched meshes
and fails if any constant in the build script is more than 0.01 mm off. It
also checks the built arm: the mount and the webcam do not cut into the fixed
jaw, the gripper servo or the moving jaw; the webcam presses 46 mm³ into the
tapered walls (the clamp), and nothing else overlaps; both jaw tips land in
the bottom half of the webcam's image.

## Fitting the mount to the real webcam

The photos and the measured parts leave the webcam's pose a few degrees off,
which shows up as the jaws sitting tens of pixels away from where the
simulated `gripper_cam` draws them. `assets/robots/so_follower/fit_wrist_camera.py`
fits it from one frame of the real webcam. On 2026-10-03 it took the outline
of the fixed jaw from 7.2 px to 4.8 px from the frame's edges, on average:

![The fixed jaw's outline over a real gripper_cam frame, before and after the fit](../media/wrist_camera_fit.jpg)

**What it fits.**

- _Only the fixed jaw._ It is bolted to the mount, so it stands still in the
  webcam's image whatever the joints do; the moving jaw moves with the
  gripper's opening and is left out. `check_so_follower.py` prints where
  each jaw tip lands on the sensor: the fixed jaw's is the one left of the
  moving jaw's.
- _The score._ The insert's mesh is projected through the model's camera, and
  each point of its outline is scored by its distance to the nearest edge in
  the frame (OpenCV Canny), capped at 10 px so the desk and cables cannot
  pull the fit; the score is the mean.
- _Two angles._ `MOUNT_TURN_DEG`, about the bolt, the one freedom the photos
  left open, moves the jaw across the image, about 11 px a degree.
  `OPTICS_TILT_DEG`, about the image's x through the lens, moves it up and
  down. A tilted webcam body would also move it up and down, but cuts into
  the cradle in `check_so_follower.py`; a lens or sensor set askew in the
  webcam does not, so the tilt sits on the camera frame alone. A grid of
  0.25 degree steps over ±3 degrees around the model's angles is searched.

**Steps.**

1. Render a reference with the model as built: `gripper_cam` at frame 0 sees
   only the jaws, which is all the fit needs. One reach episode of v1's
   recorder on the CPU image is enough:

   ```sh
   docker run --rm -v "$PWD:/workspace:ro" -v "$PWD/dataset/camera_check_hdf5:/out" \
     -v isaaclab-cpu-cache:/root/.cache -w /workspace -e PYTHONPATH=/workspace/src \
     isaaclab3-newton-cpu:v3.0.0 /opt/IsaacLab/.venv/bin/python -m mahjong_lab.scripts.record \
     --num-tiles 1 --episodes 1 --envs 1 --chunk 1 --out /out
   PYTHONPATH=src uv run python -m data.isaaclab_to_lerobot \
     dataset/camera_check_hdf5/reach01/seed0.hdf5 \
     --repo-id local/camera_check --root dataset/camera_check --include-failed
   ```

2. Tighten the mount's bolt, open the jaws to about 16 mm between the tips
   (frame 0's gripper, 9.1), hold the arm still, and save a frame with `s`
   in `compare_camera.py`, turned the right way up and remapped through the
   scene's lens:

   ```sh
   uv run scripts/real/compare_camera.py --camera <index> --key gripper_cam \
     --intrinsics experiments/mahjong/results/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
     --dataset dataset/camera_check --episode 0 --frame 0
   ```

3. Fit it. The script prints the change to each angle, the values to set,
   and writes `<frame>_fit.png` with the outline now (yellow) and at the best
   fit (green):

   ```sh
   uv run assets/robots/so_follower/fit_wrist_camera.py \
     outputs/compare_camera/<time>_gripper_cam_real_remapped.png
   ```

4. Set `MOUNT_TURN_DEG` and `OPTICS_TILT_DEG` in `build_so_follower.py`, run
   `build_so_follower.py`, `check_so_follower.py`,
   `scripts/mahjong/build_scene.py` and `check_scene.py`, render the reference again (step 1)
   and refit: the best change is then 0 for both.

**Pitfalls.**

- _A loose bolt._ The mount turns on its one bolt. A fit on frames taken
  before it was tightened put the optics tilt about 6 degrees away from a fit
  after; tighten it, and check that pushing the mount does not move the
  fixed jaw in the overlay.
- _Blur._ Edges in a blurred frame barely tell the angles apart: the script
  warns below a sharpness (variance of the Laplacian) of 150, when the best
  fits spread over more than a degree, and when the best fit sits at the
  edge of the search. One blurred frame here put the best fit 3 degrees off.
- _A stale reference._ After changing the model, render the reference again;
  datasets rendered before carry the old camera.
- _The image's way up._ The owner's webcam gives its frames upside down
  relative to the model, hence `--rotate-180` (step 5 above).

## Mount

These dimensions were measured on the STL:

| Feature      | Measured                                                                            |
| ------------ | ----------------------------------------------------------------------------------- |
| Tab          | 22 × 17 × 8 mm, face normal (0, 3, -2) / √13                                        |
| Bolt hole    | Ø3.4, 11 mm from the tab's round end, counterbored 3 mm deep for the head           |
| Cradle floor | 4 mm thick, a Ø20 hole for the lens, rounded underneath, in line with the bolt hole |
| Cradle walls | 27 mm apart at the floor, 25.4 mm at 20 mm up: they clamp the webcam's 26 mm        |
| M3 x 35 pair | along y through both walls, 21.5 mm above the floor, over the webcam's back         |

The mount is printed in Bambu Lab PLA Basic Black (10101), like the trays
and the rack, and rendered with their estimate, sRGB `#262626` with some
gloss; its material is `/so101/Looks/PLABlack`, outside `/so101/Materials`,
so the arm's gold leaves it black. Its mass is at the arm's
50 % infill of 1240 kg/m³ (see [Masses](../docs/physical_model.md#masses)): 13.4 g. The STL has one small unclosed
hole; it is filled for the volume only.

## Webcam

No 3D model of the webcam was found; the only Vinmooog models on
Printables and in upstream are mounts for it. It is drawn here as a
70 × 26 mm stadium, 20 mm deep, with rounded front and back edges, a
Ø19 × 3 mm lens bezel and Ø11 glass. There is no clip stand, no neck and
no USB cable.

`vinmooog_webcam.usda`'s frame is the camera's as USD has it: origin at the
front of the lens, looking down -z, +y up in the image. `gripper_cam` in the
light box scenes sits at its origin.

| Spec            | Value                  | Source                                                            |
| --------------- | ---------------------- | ----------------------------------------------------------------- |
| Body            | 70 × 26 × 23 mm        | listing drawing, 23 mm including the lens                         |
| Bezel           | Ø19 × 3 mm             | estimate from the drawing, checked against the cradle             |
| Resolution      | 1920 × 1080, 30 fps    | listing                                                           |
| Focal length    | 3.6 mm                 | listing                                                           |
| Sensor          | not published          |                                                                   |
| USD aperture    | 2.71 × 2.03 mm         | calibrated at 640 × 480 on 2026-10-03: 850 px, 41.25 degrees HFOV |
| Mass            | 18 g                   | weighed, without the clip stand                                   |
| Lens in gripper | (-5.2, 68.3, -26.0) mm | computed                                                          |

`WEBCAM_CAMERA` in the script holds the [calibrated](../../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正) field of
view; the lens's distortion and its principal point, (373, 214), are not
modelled.
