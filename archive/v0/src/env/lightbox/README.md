# Light box environment (`src/env/lightbox/`)

English | [繁體中文](README_zh_hant.md)

The SO-101 mahjong light box: an arm in an open-front light box, with a foam
pad, mahjong tiles, placement trays and a mahjong rack. The scenes and the
design behind them are in [`assets/scenes/lightbox`](../../../assets/scenes/lightbox/README.md);
this directory holds the code that simulates them, in two packages:

| Package     | Runs on                                               | Contents                                                                                                                                                                          |
| ----------- | ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `newton/`   | Newton directly, without Isaac Lab or Kit             | the scene, cameras and viewer (`scene`), scripted policies (`pick_place`, `stand_tile`, `hand`, `rack`), recording (`record_pick_place`, `record_rack`, `record_reach`, `record`) |
| `isaaclab/` | Isaac Lab, on Newton (local CPU) or PhysX (cloud GPU) | the tasks below, their layout, success checks and IK model, and the modules in [Isaac Lab modules](#isaac-lab-modules)                                                            |

`notes/` records how the Isaac Lab tasks were brought up, the problems hit and
how they were solved, and open questions:
[`notes/2026-10-01-isaaclab-bringup.md`](notes/2026-10-01-isaaclab-bringup.md)
(in Traditional Chinese). Why `Sim` runs MuJoCo without its midphase, and the
Newton bug behind it:
[`notes/2026-10-03-gripper-inertia-and-midphase.md`](notes/2026-10-03-gripper-inertia-and-midphase.md).

Everything runs as a module from the repository root with `PYTHONPATH=src`, in
Isaac Lab's Python 3.12 venv: `python -m env.lightbox.newton.rack --headless`.
`scripts/newton/newton_view.sh`, `scripts/newton/record_pick_place.sh`,
`scripts/newton/record_reach.sh` and `cloud/skypilot/isaaclab/lab.sh` set this up.

> [!NOTE]
> On 2026-10-03, with the 12 V servo parameters and `ServoFeedforward`
> making up for the arm's sag (see
> [Effect](../../../../../assets/robots/so_follower/docs/physical_model.md#effect) in
> `assets/robots/so_follower`), `env.lightbox.newton.scene --headless` and
> `env.lightbox.isaaclab.smoke` (`physics=newton_mjwarp`) pass, and every
> Newton scripted policy, the shelved ones included, succeeded in 20 of 20
> episodes at seed 0 in the local CPU image.

## Newton modules

| Module                                                                                                         | Purpose                                                                         |
| -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `env.lightbox.newton.scene`                                                                                    | the viewer; `--headless` checks the physics, both cameras and `tile_seated()`   |
| `env.lightbox.newton.pick_place`                                                                               | pick a tile up and seat it in a tray                                            |
| `env.lightbox.newton.stand_tile`                                                                               | stand a tile up on its short end                                                |
| `env.lightbox.newton.hand`                                                                                     | stand two tiles up side by side as a hand                                       |
| `env.lightbox.newton.rack`                                                                                     | set tiles up in the rack; `--task rack_one`, `rack`, `pick` or `sequence`       |
| `env.lightbox.newton.record_pick_place`, `env.lightbox.newton.record_rack`, `env.lightbox.newton.record_reach` | record episodes for `src/data/sim_to_lerobot.py` to turn into a LeRobot dataset |
| `env.lightbox.newton.record`                                                                                   | record rigid body poses for `scripts/replay/build_replay_stage.py` to replay    |

Each policy module opens a viewer by default and runs scored episodes with
`--headless`; [`assets/scenes/lightbox`](../../../assets/scenes/lightbox/README.md) describes
each policy and its results. `scripts/newton/newton_view.sh <name>` starts the
viewers.

### Recording a LeRobot dataset

`scripts/newton/record_pick_place.sh` runs the scripted pick-and-place policy at 30 Hz and
saves each episode, with both camera images, to `dataset/sim_raw/pick_place`
as an `.npz` in radians. `src/data/sim_to_lerobot.py` then converts them on the
host into a local LeRobot dataset in `dataset/so101_pick_place_sim`, in the
SO-101 follower's units: degrees for the arm and 0 to 100 for the gripper.
`dataset/` is gitignored and nothing is pushed to the Hub.

```
for s in 0 1 2 3 4; do
  scripts/newton/record_pick_place.sh --episodes 10 --seed "$s" &
done; wait
uv run python src/data/sim_to_lerobot.py
```

On the host in [Measured throughput](../../../../../../docker/isaaclab-newton-cpu/README.md#measured-throughput), these 50 episodes
took 1136 s to record, 94 to 175 s per episode with five containers in
parallel, and 180 s to convert. Each container used only about one core (about
104% in `docker stats`) of the two it was given, since ray tracing the cameras
does not spread across cores. Ten containers, each with `--cpus 1` in place of
the script's `--cpus 2` and a distinct `--seed`, should then record the same 50 episodes nearly twice as fast,
in about 10 minutes; this is untested.

## Isaac Lab tasks

From easier to harder.

| Task id                        | Scene                           | Goal                                                         | Time |
| ------------------------------ | ------------------------------- | ------------------------------------------------------------ | ---- |
| `Mahjong-ReachSingle-SO101-v0` | `scene_reach_single.usda`       | hover the closed jaws over the 2 of dots, alone on the pad   | 15 s |
| `Mahjong-ReachFixed-SO101-v0`  | `scene_reach.usda`              | of seven tiles, hover over the 2 of dots                     | 15 s |
| `Mahjong-ReachRandom-SO101-v0` | `scene_reach.usda`              | of seven tiles, hover over the one the instruction names     | 15 s |
| `Mahjong-TrayRound-SO101-v0`   | `scene.usda`, tray `round_5mm`  | seat the red dragon in the round tray's pocket, at any yaw   | 20 s |
| `Mahjong-TrayRect-SO101-v0`    | `scene.usda`, tray `rect_5x3mm` | seat the red dragon in the tile-shaped pocket, turned to fit | 20 s |
| `Mahjong-Stand-SO101-v0`       | `scene_stand.usda`              | stand the red dragon up on its end, glyph facing the arm     | 30 s |
| `Mahjong-RackOne-SO101-v0`     | `scene_rack_one.usda`           | set the red dragon in the rack against the stop              | 50 s |
| `Mahjong-RackTwo-SO101-v0`     | `scene_rack.usda`               | set the red dragon, then the green dragon, in the rack       | 90 s |

Set aside for now, in `isaaclab/shelved/`: they need the tiles' faces read.

| Task id                     | Scene                 | Goal                                                    | Time  |
| --------------------------- | --------------------- | ------------------------------------------------------- | ----- |
| `Mahjong-Pick-SO101-v0`     | `scene_pick.usda`     | of five tiles, set only the 2 of characters in the rack | 60 s  |
| `Mahjong-Sequence-SO101-v0` | `scene_sequence.usda` | set the 1, 2 and 3 of characters in the rack in order   | 130 s |

- Importing `env.lightbox.isaaclab` registers the tasks;
  `env.lightbox.isaaclab.shelved`, the shelved ones too.
- An episode ends when its time runs out or the task's success check passes:
  `terminations.py` has the Newton examples' checks (`tile_reached()`,
  `tile_seated()`, `tile_standing()`, `tiles_in_rack()`), batched in torch. There are no
  rewards yet, and a reset puts the tiles and the tray back where the scene
  has them.
- The tray tasks spawn the tray as a kinematic rigid body
  (`lab/tray_<variant>.usda`), so a runner can move it per episode.
- `scripts/lightbox/build_lightbox.py` writes the assets and the layout to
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

| Module                                                                           | Purpose                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `env.lightbox.isaaclab.smoke`                                                    | holds the arm in its initial pose and lets the tiles settle, then checks that the arm drifts < 2 mm and the tiles move < 1 mm; `--hold` keeps playing for a viewer                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `env.lightbox.isaaclab.check_kinematics`                                         | compares the link poses of the Isaac Lab articulation with the FK of the IK model the policy uses                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `env.lightbox.isaaclab.scripted`                                                 | runs the task's Newton scripted policy (`pick_place`, `stand_tile` or `rack`) in Isaac Lab, stepping every environment together, with the task's terminations off, and judges the outcome with its success check. `--video_dir` records RTX video from `side_cam` and `gripper_cam` (notes 3.11); `--dataset_dir` writes to disk while recording, one npz per environment for `src/data/sim_to_lerobot.py` to turn into a LeRobot dataset (notes 4.4, 4.7), plus `timing.json` with the time per stage; `--action_noise_std` perturbs the arm joints' targets with correlated noise for DART-style demonstrations, the datasets keeping the policy's own targets as the action; `--randomize` turns on domain randomization of the reach tasks (`camera`, `light`, `arm`, or `all`; see [experiments/mahjong](../../../../../experiments/mahjong/v0_pipeline_zh_hant.md#domain-randomization選用reach-task)) |
| `env.lightbox.isaaclab.serve`                                                    | serves the task to a LeRobot policy over WebSocket, for `lerobot-eval --env.type=mahjong`; see [Evaluating a LeRobot policy](#evaluating-a-lerobot-policy)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `env.lightbox.isaaclab.diag_drives`, `env.lightbox.isaaclab.diag_mass_and_drive` | for debugging: inspect the joint drives, masses and centers of mass, and the effect of gravity                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |

## Evaluating a LeRobot policy

LeRobot and Isaac Lab cannot share a Python environment (see
[the dependency conflict](../../../../../../README.md#lerobot-and-isaac-lab-dependency-conflict)),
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
  --task Mahjong-TrayRect-SO101-v0 --num_envs 2 --host 0.0.0.0 \
  --device cpu physics=newton_mjwarp

# In another terminal, once the server prints "listening":
PYTHONPATH=src uv run lerobot-eval --policy.path=<checkpoint> \
  --env.discover_packages_path=env.lightbox.lerobot_plugin --env.type=mahjong \
  --env.task=Mahjong-TrayRect-SO101-v0 \
  --eval.batch_size=2 --eval.n_episodes=10 --output_dir=outputs/eval/tray_rect
```

> [!WARNING]
> The local run checks the plumbing, not the policy. Newton's renderer
> leaves out the foam pad and renders `gripper_cam` black, unlike the RTX
> frames the datasets hold, and on MuJoCo-Warp the tiles sink
> ([notes](notes/2026-10-01-sts3215-and-mjwarp.md)). Evaluate on PhysX with
> RTX on a cloud GPU, [below](#on-a-cloud-gpu).

On 2026-10-02, with an untrained ACT built from the features and stats of
`dataset/so101_pick_place_sim`, `lerobot-eval` ran TrayRect with 2
environments at about 3.4 steps a second (Docker with 4 CPUs on the Mac in
[Compute](../../../../../../README.md#compute)), 600 steps an episode.

### On a cloud GPU

`cloud/skypilot/isaaclab/lab.sh eval` runs both processes on the Isaac Lab pod. It
copies the checkpoint to the same path there and runs `serve --lerobot_eval`,
which starts `lerobot-eval` in the repository's uv environment before Isaac
Lab launches, serves only it, and ends with its status. It then pulls
`outputs/eval/<task>_<time>/`: `eval_info.json`, lerobot-eval's videos of the
first 10 episodes and, with Kit, the viewport's clips.

```sh
CLUSTER=isaaclab-eval ACCEPT_EULA=Y cloud/skypilot/isaaclab/lab.sh up
# Watch env_0 on the VNC display (lab.sh vnc in another terminal); the
# viewport is recorded too.
CLUSTER=isaaclab-eval cloud/skypilot/isaaclab/lab.sh eval \
  outputs/lerobot/<job name>/checkpoints/last/pretrained_model \
  Mahjong-TrayRound-SO101-v0 --num_envs 2 --n_episodes 2 \
  --eval_arg=--policy.n_action_steps=1 --eval_arg=--policy.temporal_ensemble_coeff=0.01
# The success rate, headless:
CLUSTER=isaaclab-eval cloud/skypilot/isaaclab/lab.sh eval <pretrained_model> <task> \
  --viz none --num_envs 25 --n_episodes 50 --eval_arg=...
```

- The checkpoint's path is relative to the repository root. Each
  `--eval_arg` passes one more argument to `lerobot-eval`; the rest go to
  `serve`.
- A client that fails before it connects, e.g. on a missing package, stops
  the server once it listens, so the job does not wait forever, and `serve`
  exits with the client's status (checked on the CPU image with a stand-in
  `uv` that exits 3).
- With Kit, `--viewport_video_dir` (which `lab.sh eval` sets) records the
  viewport at 30 fps of simulated time, in 1280 x 720 clips of
  `--clip_seconds` (default 20). The clips play at real speed however slowly
  the simulation ran. A clip's frames stay in memory until it is written,
  about 1.7 GB for 20 s, and writing it pauses the simulation; the first
  frame is black.

**Speed.** The server prints the mean time per step of each stage every 100
steps: `sim` (physics, and rendering with Kit), `observe` (the frames off the
GPU, and rendering when headless) and `outside` (encoding, the WebSocket, and
the client's image handling and policy). `--env.report_every=100`, which
`serve --lerobot_eval` passes, has the client split `outside` the same way:
`encode`, `round trip` (the server's step, the transfer both ways and the
server's encoding), `decode`, `other requests` (such as `render`) and
`caller` (LeRobot's processing and the policy). A step is 1/30 s simulated. On a
RunPod A40 on 2026-10-02, ACT with temporal ensembling, over 100 steps:

| `--viz` | Environments | sim    | observe | outside | Per step | Environment steps/s |
| ------- | ------------ | ------ | ------- | ------- | -------- | ------------------- |
| kit     | 1            | 185 ms | 6 ms    | 45 ms   | 0.24 s   | 4.2                 |
| kit     | 25           | 767 ms | 46 ms   | 613 ms  | 1.43 s   | 17.5                |
| none    | 25           | 86 ms  | 686 ms  | 505 ms  | 1.28 s   | 19.5                |
| none    | 50           | 104 ms | 1493 ms | 1416 ms | 3.01 s   | 16.6                |

- Rendering costs about 160 ms a frame plus about 25 ms per environment (its
  two 640 x 480 RTX cameras, with DLAA). Headless, Kit renders when the
  cameras are read, so the time moves from `sim` to `observe`; the viewport
  itself costs about 40 ms.
- `outside` grows by about 20 ms per environment, so 50 environments are
  slower than 25.
- Even one environment runs at about a seventh of real time, so the VNC view
  is never smooth; watch the recorded clips instead.
- On a RunPod L40S, the full run below, Kit and 25 environments: `sim`
  about 330 ms and `observe` about 55 ms, half the A40's, and `outside`
  about 485 ms, so about 0.87 s a step (29 environment steps/s). The client
  splits `outside` into about 220 ms of transfer and the server's encoding
  (the round trip of about 610 ms less the server's 390 ms) and about 255 ms
  of `caller`: the WebSocket carries 46 MB of frames a step at about
  200 MB/s, and the policy runs ACT's ResNet on 50 frames a step on the GPU
  Kit renders on. While `lerobot-eval` records its videos, the first 10
  episodes, `render` adds another 80 to 180 ms a step, resending frames the
  client already has.
- The server renders once per client step. Isaac Lab renders every
  `render_interval` physics steps whether a camera reads or not, and only the
  second control step's frames are observed, so `render_once_a_frame()`
  doubles it. Before that, 10 environments took 1.0 s a step.

**Results.** TrayRound with `act_20261001_192334` (ACT, 50,000 steps on
`dataset/mahjong_isaac/tray_round`), `lerobot-eval`'s seeds from 1000,
on 2026-10-02:

| Action chunks                                                            | GPU  | Episodes     | Succeeded |
| ------------------------------------------------------------------------ | ---- | ------------ | --------- |
| ACT's default: plans 100 steps (3.3 s) at a time                         | A40  | 10           | 0         |
| Temporal ensembling (`n_action_steps=1`, `temporal_ensemble_coeff=0.01`) | A40  | 35 (10 + 25) | 4 (11 %)  |
| Temporal ensembling, a complete run                                      | L40S | 50 (25 + 25) | 5 (10 %)  |

- The A40 runs were stopped after their first batch to change a setting.
  The complete run took 21 minutes for 2 batches of 600 steps, 2.5 of them
  `lerobot-eval` writing its videos; episodes 3, 13, 37, 42 and 45
  succeeded, none in env_0, so the viewport's clips show failures only. The
  clips are fixed 20 s spans, not episodes.
- The policy reaches the tile but grasps imprecisely: the jaws land on top
  of it, or push it aside, and stay there. Open loop on two of its training
  episodes, its actions are off by 1.5 to 2 degrees per joint on average
  (wrist roll about 4), and up to 10 to 28 degrees.
- In the success checked in its video, the tile is in the tray but still in
  the jaws when the check passes (see `terminations.py`).

**Replay check.** A weak policy and an evaluation that drifts from the
recording fail alike. `env.lightbox.replay` tells them apart: it replays a
dataset's own actions through the server at 30 fps, as a policy acts, from
the layouts they were recorded on (`reset(options={"layout_seed": s})`,
which lays them out as `scripted --seed s` did). On a RunPod A40 on
2026-10-02, all 50 episodes the checkpoint was trained on succeeded again,
so the evaluation matches the recording and the 10 % is the policy's:

```sh
CLUSTER=isaaclab-replay ACCEPT_EULA=Y cloud/skypilot/isaaclab/lab.sh up
CLUSTER=isaaclab-replay cloud/skypilot/isaaclab/lab.sh push \
  dataset/mahjong_isaac/tray_round dataset/mahjong_isaac/tray_round
CLUSTER=isaaclab-replay cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.serve \
  --task Mahjong-TrayRound-SO101-v0 --num_envs 20 --once --viz none
# In another terminal, once it listens:
ssh isaaclab-replay 'cd ~/sky_workdir && PYTHONPATH=src ~/.local/bin/uv run \
  --frozen --no-dev python -m env.lightbox.replay \
  --root dataset/mahjong_isaac/tray_round --episodes 0-49 \
  --out outputs/replay/tray_round.json'
```

- The first frames were 1.5 to 4.3 off the recordings' (mean absolute
  difference, 0 to 255). Episodes replayed on the wrong seed's layouts were
  about 17 off; the script flags anything past 10.
- Each success came at steps 144 to 201, 72 to 75 steps before its
  recording ended: the recordings go on while the arm backs away.
- The joints followed the recorded states within 0.2 to 0.7 degrees on
  average (wrist roll 0.7, the gripper 0.1 on 0 to 100). That run counted
  the step each episode ended on, whose state Isaac Lab had already reset,
  so the drift is overstated; the script now leaves that step out.
- The dataset now holds 60 episodes: the last 10 are seed 3's, recorded
  with 10 environments after the checkpoint was trained. Replay them on
  their own with `--episodes 50-59 --first-episode 50 --first-seed 3
--per-seed 10`.

**Not tested yet:**

- Any other task, or checkpoint: only TrayRound has a policy.
- Replaying episodes 50 to 59, and the joints' drift without the reset
  step.
- Sharing the frames through shared memory instead of the WebSocket, about
  220 ms a step on the L40S; answering `render` from the client's last
  observation instead of the server.
- The RTX 6000 Ada; smaller frames (needs a dataset and policy at that
  size), or RTX settings other than the dataset's.
- The host's memory while a viewport clip is held: the complete run wrote
  its 600-frame clips without trouble, but the peak was not measured.

## Comparing the real cameras

Three tools set the real `side_cam` and `gripper_cam` against the frames the
simulator rendered for them. They only compare: neither the cameras nor the
scene change.

| Tool                               | Runs in                     | Does                                                                                               |
| ---------------------------------- | --------------------------- | -------------------------------------------------------------------------------------------------- |
| `scripts/real/calibrate_camera.py` | uv, from its PEP 723 header | calibrates a webcam's intrinsics at 640 x 480, after OpenCV's Python calibration tutorial          |
| `scripts/real/compare_camera.py`   | uv, from its PEP 723 header | overlays a live webcam on a dataset frame of the same camera, seen through the scene's lens        |
| `scripts/real/hold_pose.py`        | uv, from its PEP 723 header | holds the real follower at a dataset frame's joint state, closing the servos' sag, then returns it |

**1. Intrinsics, once per camera.** Make the chessboard as
[experiments/mahjong](../../../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正)
describes (Traditional Chinese only). Print it at 100 % scale, fix it to
something flat, and measure a square; set the camera's focus first, as the
intrinsics hold only at the focus they were measured at. Neither script sets
focus or exposure.

```sh
uv run scripts/real/calibrate_camera.py outputs/camera_calib/side_cam \
  --camera 0 --square-mm 20.0
```

Save 20 to 30 views with Space once the board's corners are drawn: near and
far, tilted up to about 45 degrees, the board reaching every edge and corner
of the frame. `q` calibrates from the saved views, prints each view's
reprojection error and writes `intrinsics.json` next to them. Without
`--camera`, it only calibrates again, for example after deleting a bad view.
On 20 rendered views of a known pinhole lens with noise and no distortion, it
recovered the focal lengths within 0.2 % and the principal point within 0.5 px.

**2. `side_cam`.** Set the scene up as in the reference frame, then move the
real C920 until the pad, rack and walls line up:

```sh
uv run scripts/real/compare_camera.py --camera 0 --key side_cam \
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
uv run scripts/real/hold_pose.py \
  --port <port> --id <robot id> \
  --dataset dataset/so101_sequence_isaac_rtx --episode 0 --frame 60
uv run scripts/real/compare_camera.py --camera 1 --key gripper_cam \
  --intrinsics outputs/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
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

The image is built from `../docker/isaaclab-newton-cpu/Dockerfile`, with Isaac Lab
at `c9f9e22` on `develop`.

## Cloud (SkyPilot, RunPod, Isaac Sim)

Run from the repo root. `.env` must hold `SKYPILOT_DOCKER_PASSWORD` (a GitHub
classic PAT with only `read:packages`). `lab.sh` passes its arguments to
`python` on the pod, with `PYTHONPATH` set to `src/`.

```sh
ACCEPT_EULA=Y cloud/skypilot/isaaclab/lab.sh up          # start, install, run the PhysX smoke test
cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.scripted --task Mahjong-RackTwo-SO101-v0 --num_envs 4 --viz none
cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.smoke --viz none physics=newton_mjwarp   # same machine, Newton instead
cloud/skypilot/isaaclab/lab.sh viser -m env.lightbox.isaaclab.smoke --num_envs 4 --hold             # browser: http://localhost:8080
cloud/skypilot/isaaclab/lab.sh gui -m env.lightbox.isaaclab.smoke --num_envs 4 --viz kit --hold     # Isaac Sim GUI on the VNC display
cloud/skypilot/isaaclab/lab.sh vnc                                                                  # watch with TigerVNC
cloud/skypilot/isaaclab/lab.sh down
```

`up` takes the cluster down and launches again on another host, up to
`UP_TRIES` (default 3) times, when the host is at fault: no GPU free, a driver
older than `lab.yaml`'s `MIN_DRIVER` (Isaac Lab's PyTorch is built for CUDA 13
and needs R580 or later), no NVIDIA graphics libraries, still pulling the
image after `UP_PULL_MINUTES` (default 25), or a smoke test slower than
`UP_MAX_SMOKE_MS` (default 150) per step. Hosts with the same GPU can differ a
lot: A40s took 29 to 40 ms per step and an RTX 4090 24, but one RTX 4090 host
took 377 and then recorded 5 times or more slower. `UP_GPUS` (e.g.
`RTX4090:1`) picks the GPU instead of `lab.yaml`. SkyPilot 0.13 cannot ask RunPod for
a driver or CUDA version; one evaluation on 2026-10-04 met two hosts on 570 and
two that took over 20 minutes to pull. Other failures keep the cluster for
debugging.

### Recording a LeRobot dataset

```sh
cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.scripted --task Mahjong-Sequence-SO101-v0 \
  --num_envs 4 --viz none --dataset_dir dataset/isaac_raw/sequence      # PhysX + two RTX cameras, 30 fps
cloud/skypilot/isaaclab/lab.sh convert dataset/isaac_raw/sequence so101_sequence_isaac_rtx  # convert on the pod, pull into dataset/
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
- `record_dataset` on ReachRandom (short episodes, about 90 steps), 20
  environments and 20 episodes a batch, measured on an A40 (2026-10-03) and an
  RTX 4090 (2026-10-04):

  | Per batch                 | A40              | RTX 4090         |
  | ------------------------- | ---------------- | ---------------- |
  | Simulating and rendering  | about 110 s      | about 31 s       |
  | Starting Kit              | about 30 s       | about 20 s       |
  | Recording a batch         | about 195 s      | about 77 s       |
  | Episodes an hour          | about 370        | about 935        |
  | 1,000 episodes on one pod | 2.7 hours, $1.33 | 1.1 hours, $0.79 |
  - A batch's raw HDF5 is about 8.6 GB. `record_dataset` converts one batch
    while it records the next and deletes it once converted, so the disk peaks
    at about two batches however many episodes there are. On the A40,
    converting and recording a batch both take about 195 s; on the 4090,
    converting keeps up with recording.
  - On the 4090, 20 environments peak at about 16 GB of VRAM headless and
    17.9 GB with `--viz kit` (to watch over VNC), of 24.5 GB. That suggests at
    most about 30 to 35 environments, untested; more environments spread the
    batch's fixed 45 s or so, but converting may fall behind. RunPod's catalog
    lists the 4090 with 29 GB of RAM; the two pods' cgroup limits were 125 and
    167 GB.
  - With `--viz kit`, a pod's first Kit start compiles shaders, about 7
    minutes this time.

- `ACCEPT_EULA=Y` means you accept the NVIDIA Isaac Sim license terms.
- The host's driver must be ≥ 580.95.05 (PyTorch for CUDA 13). If it is
  older, setup fails right away; launch another machine.
- The cluster goes `down` after 20 idle minutes; an open SSH tunnel for VNC or
  Viser counts as activity.
- RunPod only: SkyPilot 0.13's Vast integration does not work yet (see notes
  5.2).
