# Light box environment (`src/env/lightbox/`)

English | [繁體中文](README_zh_hant.md)

The SO-101 mahjong light box: an arm in an open-front light box, with a foam
pad, mahjong tiles, placement trays and a mahjong rack. The scenes and the
design behind them are in [`assets/scenes/lightbox`](../../../assets/scenes/lightbox/README.md);
this directory holds the code that simulates them, in two packages:

| Package     | Runs on                                               | Contents                                                                                                                                                          |
| ----------- | ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `newton/`   | Newton directly, without Isaac Lab or Kit             | the scene, cameras and viewer (`scene`), scripted policies (`pick_place`, `stand_tile`, `hand`, `rack`), recording (`record_pick_place`, `record_rack`, `record`) |
| `isaaclab/` | Isaac Lab, on Newton (local CPU) or PhysX (cloud GPU) | the tasks below, their layout, success checks and IK model, and the modules in [Isaac Lab modules](#isaac-lab-modules)                                            |

`notes/` records how the Isaac Lab tasks were brought up, the problems hit and
how they were solved, and open questions:
[`notes/2026-10-01-isaaclab-bringup.md`](notes/2026-10-01-isaaclab-bringup.md)
(in Traditional Chinese).

Everything runs as a module from the repository root with `PYTHONPATH=src`, in
Isaac Lab's Python 3.12 venv: `python -m env.lightbox.newton.rack --headless`.
`scripts/newton_view.sh`, `scripts/record_pick_place.sh` and
`skypilot/isaaclab/lab.sh` set this up.

> [!WARNING]
> With the 12 V servo parameters the arm sags (up to 16.9 mm), so the headless
> checks in both packages currently fail and the scripted policies miss their
> grasps. The policies need targets that make up for the sag; see
> [Effect](../../../assets/robots/so_follower/README.md#effect) in
> `assets/robots/so_follower`.

## Newton modules

| Module                                                                     | Purpose                                                                         |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `env.lightbox.newton.scene`                                                | the viewer; `--headless` checks the physics, both cameras and `tile_seated()`   |
| `env.lightbox.newton.pick_place`                                           | pick a tile up and seat it in a tray                                            |
| `env.lightbox.newton.stand_tile`                                           | stand a tile up on its short end                                                |
| `env.lightbox.newton.hand`                                                 | stand two tiles up side by side as a hand                                       |
| `env.lightbox.newton.rack`                                                 | set tiles up in the rack; `--task rack_one`, `rack`, `pick` or `sequence`       |
| `env.lightbox.newton.record_pick_place`, `env.lightbox.newton.record_rack` | record episodes for `src/data/sim_to_lerobot.py` to turn into a LeRobot dataset |
| `env.lightbox.newton.record`                                               | record rigid body poses for `scripts/build_replay_stage.py` to replay           |

Each policy module opens a viewer by default and runs scored episodes with
`--headless`; [`assets/scenes/lightbox`](../../../assets/scenes/lightbox/README.md) describes
each policy and its results. `scripts/newton_view.sh <name>` starts the
viewers.

### Recording a LeRobot dataset

`scripts/record_pick_place.sh` runs the scripted pick-and-place policy at 30 Hz and
saves each episode, with both camera images, to `dataset/sim_raw/pick_place`
as an `.npz` in radians. `src/data/sim_to_lerobot.py` then converts them on the
host into a local LeRobot dataset in `dataset/so101_pick_place_sim`, in the
SO-101 follower's units: degrees for the arm and 0 to 100 for the gripper.
`dataset/` is gitignored and nothing is pushed to the Hub.

```
for s in 0 1 2 3 4; do
  scripts/record_pick_place.sh --episodes 10 --seed "$s" &
done; wait
uv run python src/data/sim_to_lerobot.py
```

On the host in [Measured throughput](../../../docker/isaaclab-newton-cpu/README.md#measured-throughput), these 50 episodes
took 1136 s to record, 94 to 175 s per episode with five containers in
parallel, and 180 s to convert. Each container used only about one core (about
104% in `docker stats`) of the two it was given, since ray tracing the cameras
does not spread across cores. Ten containers, each with `--cpus 1` in place of
the script's `--cpus 2` and a distinct `--seed`, should then record the same 50 episodes nearly twice as fast,
in about 10 minutes; this is untested.

## Isaac Lab tasks

From easier to harder; the level in the id is the task's place in that
order.

| Task id                          | Scene                           | Goal                                                         | Time |
| -------------------------------- | ------------------------------- | ------------------------------------------------------------ | ---- |
| `Mahjong-L3a-TrayRound-SO101-v0` | `scene.usda`, tray `round_5mm`  | seat the red dragon in the round tray's pocket, at any yaw   | 20 s |
| `Mahjong-L3b-TrayRect-SO101-v0`  | `scene.usda`, tray `rect_5x3mm` | seat the red dragon in the tile-shaped pocket, turned to fit | 20 s |
| `Mahjong-L4-Stand-SO101-v0`      | `scene_stand.usda`              | stand the red dragon up on its end, glyph facing the arm     | 30 s |
| `Mahjong-L5-RackOne-SO101-v0`    | `scene_rack_one.usda`           | set the red dragon in the rack against the stop              | 50 s |
| `Mahjong-L6-RackTwo-SO101-v0`    | `scene_rack.usda`               | set the red dragon, then the green dragon, in the rack       | 90 s |

Set aside for now, in `isaaclab/shelved/`: they need the tiles' faces read.

| Task id                        | Scene                 | Goal                                                    | Time  |
| ------------------------------ | --------------------- | ------------------------------------------------------- | ----- |
| `Mahjong-L7-Pick-SO101-v0`     | `scene_pick.usda`     | of five tiles, set only the 2 of characters in the rack | 60 s  |
| `Mahjong-L8-Sequence-SO101-v0` | `scene_sequence.usda` | set the 1, 2 and 3 of characters in the rack in order   | 130 s |

- Importing `env.lightbox.isaaclab` registers the tasks;
  `env.lightbox.isaaclab.shelved`, the shelved ones too.
- An episode ends when its time runs out or the task's success check passes:
  `terminations.py` has the Newton examples' checks (`tile_seated()`,
  `tile_standing()`, `tiles_in_rack()`), batched in torch. There are no
  rewards yet, and a reset puts the tiles and the tray back where the scene
  has them.
- The tray tasks spawn the tray as a kinematic rigid body
  (`lab/tray_<variant>.usda`), so a runner can move it per episode.
- `scripts/build_lightbox.py` writes the assets and the layout to
  `assets/scenes/lightbox/lab/` (`build_lab()`); do not edit them by hand.
- The action is the six joints' absolute position targets, in the order
  `shoulder_pan` to `gripper`. Control runs at 60 Hz and physics at 240 Hz, as
  in the `newton/` modules.

## Options

Every Isaac Lab module uses Isaac Lab's own CLI:

| Option       | Values                                                                                                                                                        |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `physics=`   | `isaacsim_physx` (default, needs Isaac Sim), `newton_mjwarp` (kit-less, also runs on a local CPU)                                                             |
| `--viz`      | `none`, `viser` (browser, port 8080), `kit` (Isaac Sim GUI; needs a display, VNC on the cloud), `newton_gl` (needs a display); comma-separate to open several |
| `--device`   | `cpu`, `cuda:0`; with PhysX and up to 16 environments, `cpu` steps 1.4 to 4 times faster than `cuda:0` (notes 3.13)                                           |
| `--num_envs` | number of parallel environments                                                                                                                               |

## Isaac Lab modules

| Module                                                                           | Purpose                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `env.lightbox.isaaclab.smoke`                                                    | holds the arm in its initial pose and lets the tiles settle, then checks that the arm drifts < 2 mm and the tiles move < 1 mm; `--hold` keeps playing for a viewer                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `env.lightbox.isaaclab.check_kinematics`                                         | compares the link poses of the Isaac Lab articulation with the FK of the IK model the policy uses                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `env.lightbox.isaaclab.scripted`                                                 | runs the task's Newton scripted policy (`pick_place`, `stand_tile` or `rack`) in Isaac Lab, stepping every environment together, with the task's terminations off, and judges the outcome with its success check. `--video_dir` records RTX video from `side_cam` and `gripper_cam` (notes 3.11); `--dataset_dir` writes to disk while recording, one npz per environment for `src/data/sim_to_lerobot.py` to turn into a LeRobot dataset (notes 4.4, 4.7), plus `timing.json` with the time per stage; `--action_noise_std` perturbs the arm joints' targets with correlated noise for DART-style demonstrations, the datasets keeping the policy's own targets as the action |
| `env.lightbox.isaaclab.serve`                                                    | serves the task to a LeRobot policy over WebSocket, for `lerobot-eval --env.type=mahjong`; see [Evaluating a LeRobot policy](#evaluating-a-lerobot-policy)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `env.lightbox.isaaclab.diag_drives`, `env.lightbox.isaaclab.diag_mass_and_drive` | for debugging: inspect the joint drives, masses and centers of mass, and the effect of gravity                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |

## Evaluating a LeRobot policy

LeRobot and Isaac Lab cannot share a Python environment (see
[the dependency conflict](../../../README.md#lerobot-and-isaac-lab-dependency-conflict)),
so the task and the policy run in two processes:

| Process                       | Runs in                     | Module                                                              |
| ----------------------------- | --------------------------- | ------------------------------------------------------------------- |
| The task, as a server         | Isaac Lab's venv            | `env.lightbox.isaaclab.serve`                                       |
| `lerobot-eval` and the policy | the repository's uv project | `env.lightbox.lerobot_plugin`, which registers `--env.type=mahjong` |

They talk through `src/env/remote/`: the client is a gymnasium `VectorEnv`
whose `reset`, `step`, `call` and `get_attr` go to the server over WebSocket,
each message one safetensors blob with a JSON header, without pickle. The
server answers only the names it allows, and keeps the simulation up between
clients, so `lerobot-eval` can run again without relaunching Isaac Lab.

- **Steps**: one client step is one frame at 30 fps, as the datasets are; the
  action, absolute joint targets, is held for two 60 Hz control steps.
- **Observations**: the joint positions and the `side_cam` and `gripper_cam`
  RGB frames at 640 x 480. The server works in radians; the plugin converts
  to and from the datasets' units (degrees, the gripper on 0 to 100) with
  `to_lerobot_units()` and `from_lerobot_units()` from
  `src/data/sim_to_lerobot.py`.
- **Resets** lay the tiles out as `scripted` does, one random generator per
  environment from the seeds `lerobot-eval` passes, and let them settle.
- **Episodes** end with `is_success` once the task's success check passes, or
  after the task's time. The check also passes for a tile still in the jaws
  (see `terminations.py`), so an episode can end before the gripper lets go.
- `--eval.batch_size` must equal the server's `--num_envs`; the plugin checks
  it, the task id (`--env.task`) and the camera shapes before the rollout.

Locally, on the CPU image, the cameras render with Newton's Warp ray tracer,
as RTX needs Kit:

```sh
docker run --rm -p 127.0.0.1:8765:8765 --cpus 4 --memory 8g \
  -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/src -w /workspace isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.isaaclab.serve \
  --task Mahjong-L3b-TrayRect-SO101-v0 --num_envs 2 --host 0.0.0.0 \
  --device cpu physics=newton_mjwarp

# In another terminal, once the server prints "listening":
PYTHONPATH=src uv run lerobot-eval --policy.path=<checkpoint> \
  --env.discover_packages_path=env.lightbox.lerobot_plugin --env.type=mahjong \
  --env.task=Mahjong-L3b-TrayRect-SO101-v0 \
  --eval.batch_size=2 --eval.n_episodes=10 --output_dir=outputs/eval/l3b
```

> [!WARNING]
> The local run checks the plumbing, not the policy. Newton's renderer
> leaves out the foam pad and renders `gripper_cam` black, unlike the RTX
> frames the datasets hold, and on MuJoCo-Warp the tiles sink
> ([notes](notes/2026-10-01-sts3215-and-mjwarp.md)). Evaluate on PhysX with
> RTX on a cloud GPU, which has not been run yet.

On 2026-10-02, with an untrained ACT built from the features and stats of
`dataset/so101_pick_place_sim`, `lerobot-eval` ran L3b with 2 environments at
about 3.4 steps a second (Docker with 4 CPUs on the Mac in
[Compute](../../../README.md#compute)), 600 steps an episode.

## Comparing the real cameras

Three tools set the real `side_cam` and `gripper_cam` against the frames the
simulator rendered for them. They only compare: neither the cameras nor the
scene change.

| Tool                          | Runs in                                  | Does                                                                                               |
| ----------------------------- | ---------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `scripts/calibrate_camera.py` | uv, from its PEP 723 header              | writes an A4 chessboard; calibrates a webcam's intrinsics at 640 x 480                             |
| `scripts/compare_camera.py`   | uv, from its PEP 723 header              | overlays a live webcam on a dataset frame of the same camera, seen through the scene's lens        |
| `env.lightbox.real.hold_pose` | the repository's uv project, for LeRobot | holds the real follower at a dataset frame's joint state, closing the servos' sag, then returns it |

**1. Intrinsics, once per camera.** Print the pattern at 100 % scale, fix it to
something flat, and measure a square; set the camera's focus first, as the
intrinsics hold only at the focus they were measured at. Neither script sets
focus or exposure.

```sh
uv run scripts/calibrate_camera.py pattern outputs/chessboard.svg
uv run scripts/calibrate_camera.py capture --camera 0 \
  --out outputs/camera_calib/side_cam --square-mm 24.0
```

Save 20 to 30 views with Space: near and far, tilted up to about 45 degrees,
the board reaching every edge and corner of the frame; the corners of saved
views stay shaded orange. `q` solves and writes `intrinsics.json` next to the
views; `solve` reruns on them. On 40 rendered views of a known lens with
distortion and noise, it recovered the focal lengths within 0.2 % and the
principal point within 1 px.

**2. `side_cam`.** Set the scene up as in the reference frame, then move the
real C920 until the pad, rack and walls line up:

```sh
uv run scripts/compare_camera.py --camera 0 --key side_cam \
  --intrinsics outputs/camera_calib/side_cam/intrinsics.json \
  --dataset dataset/so101_sequence_isaac_rtx --episode 0 --frame 0
```

The live frame is remapped through the scene's lens for that camera, read from
`assets/scenes/lightbox/scene.usda`, so the real lens's distortion and focal
length drop out and what still differs is the camera's pose. Keys: `1` blend,
`2` the sim frame's edges on the live one, `3` flicker between them, `[` `]`
blend, `g` grid, `s` save to `outputs/compare_camera/`. Episodes place the
tiles at random; align on what stays put.

**3. `gripper_cam`.** At frame 0 the wrist camera sees only the jaws against
the back wall, so that frame checks the mount and lens alone: the arm's pose
does not move the jaws in the image, only the gripper's opening does. A frame
looking down at the pad, such as frame 60 of episode 0, checks the whole
chain, the arm's calibration included. Hold the arm at that frame's state in
one terminal, from a rest pose it can return to, and compare in another:

```sh
PYTHONPATH=src uv run python -m env.lightbox.real.hold_pose \
  --port <port> --id <robot id> \
  --dataset dataset/so101_sequence_isaac_rtx --episode 0 --frame 60
uv run scripts/compare_camera.py --camera 1 --key gripper_cam \
  --intrinsics outputs/camera_calib/gripper_cam/intrinsics.json \
  --dataset dataset/so101_sequence_isaac_rtx --episode 0 --frame 60
```

`hold_pose` ramps the goal at 15 degrees a second, then nudges each goal by
the measured error, at most 5 degrees from the state, until every joint is
within 0.3; it prints the remaining errors and the offsets that took. Enter
moves the arm back to where it started and releases torque. It has not yet run
on the real arm; its tests run it against a simulated sagging follower.

## Local CPU (Newton)

```sh
docker run --rm --cpus 4 --memory 8g -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/src -w /workspace isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.isaaclab.smoke --num_envs 4 --device cpu --viz none physics=newton_mjwarp
```

To watch in a browser, add `-p 127.0.0.1:8080:8080`, switch to
`--viz viser --hold`, and open http://localhost:8080.

The image is built from `docker/isaaclab-newton-cpu/Dockerfile`, with Isaac Lab
at `c9f9e22` on `develop`.

## Cloud (SkyPilot, RunPod, Isaac Sim)

Run from the repo root. `.env` must hold `SKYPILOT_DOCKER_PASSWORD` (a GitHub
classic PAT with only `read:packages`). `lab.sh` passes its arguments to
`python` on the pod, with `PYTHONPATH` set to `src/`.

```sh
ACCEPT_EULA=Y skypilot/isaaclab/lab.sh up          # start, install, run the PhysX smoke test
skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.scripted --task Mahjong-L6-RackTwo-SO101-v0 --num_envs 4 --viz none
skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.smoke --viz none physics=newton_mjwarp   # same machine, Newton instead
skypilot/isaaclab/lab.sh viser -m env.lightbox.isaaclab.smoke --num_envs 4 --hold             # browser: http://localhost:8080
skypilot/isaaclab/lab.sh gui -m env.lightbox.isaaclab.smoke --num_envs 4 --viz kit --hold     # Isaac Sim GUI on the VNC display
skypilot/isaaclab/lab.sh vnc                                                                  # watch with TigerVNC
skypilot/isaaclab/lab.sh down
```

### Recording a LeRobot dataset

```sh
skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.scripted --task Mahjong-L8-Sequence-SO101-v0 \
  --num_envs 4 --viz none --dataset_dir dataset/isaac_raw/sequence      # PhysX + two RTX cameras, 30 fps
skypilot/isaaclab/lab.sh convert dataset/isaac_raw/sequence so101_sequence_isaac_rtx  # convert on the pod, pull into dataset/
uv run lerobot-dataset-viz --repo-id local/so101_sequence_isaac_rtx \
  --root dataset/so101_sequence_isaac_rtx --episode-index 0             # view locally with Rerun
```

- The raw npz is about 3.7 GB per episode and stays on the pod; the converted
  dataset is about 84 MB for 4 episodes.
- `convert` keeps only successful episodes by default; append
  `--include-failed` to keep the failed ones too.
- Throughput (A40, 2026-10-01): about 21 episodes an hour with 4
  environments, and about 44 with 16 (recording only). Reading back the RTX
  cameras takes most of the time; see notes 4.4 to 4.5. For how realistic the
  images look, see notes 4.6.

- `ACCEPT_EULA=Y` means you accept the NVIDIA Isaac Sim license terms.
- The host's driver must be ≥ 580.95.05 (PyTorch for CUDA 13). If it is
  older, setup fails right away; launch another machine.
- The cluster goes `down` after 20 idle minutes; an open SSH tunnel for VNC or
  Viser counts as activity.
- RunPod only: SkyPilot 0.13's Vast integration does not work yet (see notes
  5.2).
