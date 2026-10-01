# Light box environment (`src/env/lightbox/`)

English | [繁體中文](README_zh_hant.md)

The SO-101 mahjong light box: an arm in an open-front light box, with a foam
pad, mahjong tiles, placement trays and a mahjong rack. The scenes and the
design behind them are in [`assets/scenes/lightbox`](../../../assets/scenes/lightbox/README.md);
this directory holds the code that simulates them, in two packages:

| Package     | Runs on                                               | Contents                                                                                                                                                          |
| ----------- | ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `newton/`   | Newton directly, without Isaac Lab or Kit             | the scene, cameras and viewer (`scene`), scripted policies (`pick_place`, `stand_tile`, `hand`, `rack`), recording (`record_pick_place`, `record_rack`, `record`) |
| `isaaclab/` | Isaac Lab, on Newton (local CPU) or PhysX (cloud GPU) | the three tasks below, their layout and IK model, and the modules in [Isaac Lab modules](#isaac-lab-modules)                                                      |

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
> [Effect](../../../assets/robots/so100_follower/README.md#effect) in
> `assets/robots/so100_follower`.

## Newton modules

| Module                                                                     | Purpose                                                                         |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `env.lightbox.newton.scene`                                                | the viewer; `--headless` checks the physics, both cameras and `tile_seated()`   |
| `env.lightbox.newton.pick_place`                                           | pick a tile up and seat it in a tray                                            |
| `env.lightbox.newton.stand_tile`                                           | stand a tile up on its short end                                                |
| `env.lightbox.newton.hand`                                                 | stand two tiles up side by side as a hand                                       |
| `env.lightbox.newton.rack`                                                 | set tiles up in the rack; `--task rack`, `pick` or `sequence`                   |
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

| Task id                     | Scene                 | Goal                                                     |
| --------------------------- | --------------------- | -------------------------------------------------------- |
| `Mahjong-Rack-SO101-v0`     | `scene_rack.usda`     | stand the red dragon, then the green dragon, in the rack |
| `Mahjong-Pick-SO101-v0`     | `scene_pick.usda`     | of five tiles, set only the 2 of characters in the rack  |
| `Mahjong-Sequence-SO101-v0` | `scene_sequence.usda` | set the 1, 2 and 3 of characters in the rack in order    |

- Importing `env.lightbox.isaaclab` registers the tasks.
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
| `--device`   | `cpu`, `cuda:0`                                                                                                                                               |
| `--num_envs` | number of parallel environments                                                                                                                               |

## Isaac Lab modules

| Module                                                                           | Purpose                                                                                                                                                                                                                                                                                                                                                                                                                |
| -------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `env.lightbox.isaaclab.smoke`                                                    | holds the arm in its initial pose and lets the tiles settle, then checks that the arm drifts < 2 mm and the tiles move < 1 mm; `--hold` keeps playing for a viewer                                                                                                                                                                                                                                                     |
| `env.lightbox.isaaclab.check_kinematics`                                         | compares the link poses of the Isaac Lab articulation with the FK of the IK model the policy uses                                                                                                                                                                                                                                                                                                                      |
| `env.lightbox.isaaclab.scripted_rack`                                            | runs the scripted policy of `env.lightbox.newton.rack` in Isaac Lab, stepping every environment together, and judges the outcome. `--video_dir` records RTX video from `side_cam` and `gripper_cam` (notes 3.11); `--dataset_dir` writes to disk while recording, one npz per environment for `src/data/sim_to_lerobot.py` to turn into a LeRobot dataset (notes 4.4, 4.7), plus `timing.json` with the time per stage |
| `env.lightbox.isaaclab.diag_drives`, `env.lightbox.isaaclab.diag_mass_and_drive` | for debugging: inspect the joint drives, masses and centers of mass, and the effect of gravity                                                                                                                                                                                                                                                                                                                         |

## Local CPU (Newton)

```sh
docker run --rm --cpus 4 --memory 8g -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/src -w /workspace isaaclab3-newton-cpu:develop \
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
skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.scripted_rack --task Mahjong-Sequence-SO101-v0 --num_envs 4 --viz none
skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.smoke --viz none physics=newton_mjwarp   # same machine, Newton instead
skypilot/isaaclab/lab.sh viser -m env.lightbox.isaaclab.smoke --num_envs 4 --hold             # browser: http://localhost:8080
skypilot/isaaclab/lab.sh gui -m env.lightbox.isaaclab.smoke --num_envs 4 --viz kit --hold     # Isaac Sim GUI on the VNC display
skypilot/isaaclab/lab.sh vnc                                                                  # watch with TigerVNC
skypilot/isaaclab/lab.sh down
```

### Recording a LeRobot dataset

```sh
skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.scripted_rack --task Mahjong-Sequence-SO101-v0 \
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
