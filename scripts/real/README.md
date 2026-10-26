# scripts/real

English | [繁體中文](README_zh_hant.md)

Tools for the real SO follower and its cameras. [scripts](../README.md) lists
them all; this page is the guide to comparing the real cameras with the
simulator.

## Comparing the real cameras

Three tools set the real `front_cam` and `gripper_cam` against the frames the
simulator rendered for them. They only compare: neither the cameras nor the
scene change.

| Tool                  | Runs in                     | Does                                                                                               |
| --------------------- | --------------------------- | -------------------------------------------------------------------------------------------------- |
| `calibrate_camera.py` | uv, from its PEP 723 header | calibrates a webcam's intrinsics at 640 x 480, after OpenCV's Python calibration tutorial          |
| `compare_camera.py`   | uv, from its PEP 723 header | overlays a live webcam on a dataset frame of the same camera, seen through the scene's lens        |
| `hold_pose.py`        | uv, from its PEP 723 header | holds the real follower at a dataset frame's joint state, closing the servos' sag, then returns it |

**1. Intrinsics, once per camera.** Make the chessboard as
[experiments/mahjong](../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正)
describes (Traditional Chinese only). Print it at 100 % scale, fix it to
something flat, and measure a square; set the camera's focus first, as the
intrinsics hold only at the focus they were measured at. Neither script sets
focus or exposure.

```sh
uv run scripts/real/calibrate_camera.py outputs/camera_calib/front_cam \
  --camera 0 --square-mm 20.0
```

Save 20 to 30 views with Space once the board's corners are drawn: near and
far, tilted up to about 45 degrees, the board reaching every edge and corner
of the frame. `q` calibrates from the saved views, prints each view's
reprojection error and writes `intrinsics.json` next to them. Without
`--camera`, it only calibrates again, for example after deleting a bad view.
On 20 rendered views of a known pinhole lens with noise and no distortion, it
recovered the focal lengths within 0.2 % and the principal point within 0.5 px.

**2. `front_cam`.** Set the scene up as in the reference frame, then move the
real C920 until the pad and walls line up:

```sh
uv run scripts/real/compare_camera.py --camera 0 --key front_cam \
  --intrinsics experiments/mahjong/results/camera_calib/front_cam/intrinsics.json \
  --dataset dataset/mahjong_v1/reach07_v0 --episode 0 --frame 0
```

The live frame is remapped through the scene's lens for that camera, read from
`assets/scenes/mahjong/env.usda`, so the real lens's distortion and focal
length drop out and what still differs is the camera's pose. Keys: `1` blend,
`2` the sim frame's edges on the live one, `3` flicker between them, `[` `]`
blend, `g` grid, `s` save to `outputs/compare_camera/`. Episodes place the
tiles at random; align on what stays put.
[`locate_front_cam.py`](locate_front_cam.py) measures where the real camera
stands instead, from a chessboard on the pad.

**3. `gripper_cam`.** At frame 0 the wrist camera sees only the jaws, so that
frame checks the mount and lens alone: the arm's pose does not move the jaws
in the image, only the gripper's opening does. Its lens is the one
`assets/scenes/mahjong/layout.json` gives Isaac Lab (`cameras.gripper_cam`).
A later frame, with the gripper over the pad, checks the whole chain, the
arm's calibration included. Hold the arm at that frame's state in one
terminal, from a rest pose it can return to, and compare in another:

```sh
uv run scripts/real/hold_pose.py \
  --port <port> --id <robot id> \
  --dataset dataset/mahjong_v1/reach07_v0 --episode 0 --frame <frame>
uv run scripts/real/compare_camera.py --camera 1 --key gripper_cam \
  --intrinsics experiments/mahjong/results/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
  --dataset dataset/mahjong_v1/reach07_v0 --episode 0 --frame <frame>
```

`hold_pose` ramps the goal at 15 degrees a second, then nudges each goal by
the measured error, at most 5 degrees from the state, until every joint is
within 0.3; it prints the remaining errors and the offsets that took. Enter
moves the arm back to where it started and releases torque. On the real arm
it held a recorded hover to measure the tip's height
([the first real-arm test](../../experiments/mahjong/v1_pi05_real_first_test_zh_hant.md)); its tests run it against a simulated
sagging follower.

To fit the wrist mount's angles to such a frame, see
[the wrist camera](../../assets/robots/so_follower/docs/wrist_camera.md).
