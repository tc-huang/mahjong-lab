# Cameras

English | [繁體中文](cameras_zh_hant.md) · [Light box scene](../README.md)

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
  [calibrated](../../../../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正) to at 640 × 480 on 2026-10-03, a focal length of
  850 px. Its distortion and its principal point, (373, 214), are not
  modelled. See [`assets/robots/so_follower`](../../../../../../assets/robots/so_follower/README.md).
- **Side camera.** A Logitech C920. Logitech gives a 3.67 mm focal length
  and, at 1080p, a 70.42 by 43.3 degree field of view (source: [C920
  Technical Specifications](https://support.logi.com/hc/en-us/articles/360023307294-C920-Technical-Specifications),
  tier 2, vendor-published; caveat: stated for 1080p only). At 640 × 480
  the real camera, [calibrated](../../../../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正) on 2026-10-03, has a focal length of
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
  [experiments/mahjong](../../../../../../experiments/mahjong/v0_pipeline_zh_hant.md#domain-randomization選用reach-task)).

`Cameras` in `src/env/lightbox/newton/scene.py` renders color, depth and shape
index with Newton's ray-traced `SensorTiledCamera`, with a downward light
standing in for the tube and textures on. Both cameras take about 0.2 s per
frame on two CPU cores. Both viewers show the color images in the GUI and the
frustums in the scene, and refresh them twice per simulated second.
