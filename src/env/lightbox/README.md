# Isaac Lab mahjong light box tasks (`lab/`)

English | [繁體中文](README_zh_hant.md)

Isaac Lab versions of the `scene_rack`, `scene_pick` and `scene_sequence`
scenes. The same code runs on a local CPU (Docker, Newton) and on a cloud GPU
(SkyPilot, Isaac Sim); the physics and the display are chosen on the command
line.

For how it was built, the problems hit and how they were solved, and open
questions, see
[`notes/2026-10-01-isaaclab-bringup.md`](notes/2026-10-01-isaaclab-bringup.md)
(in Traditional Chinese).

## Tasks

| Task id                     | Scene                 | Goal                                                     |
| --------------------------- | --------------------- | -------------------------------------------------------- |
| `Mahjong-Rack-SO101-v0`     | `scene_rack.usda`     | stand the red dragon, then the green dragon, in the rack |
| `Mahjong-Pick-SO101-v0`     | `scene_pick.usda`     | of five tiles, set only the 2 of characters in the rack  |
| `Mahjong-Sequence-SO101-v0` | `scene_sequence.usda` | set the 1, 2 and 3 of characters in the rack in order    |

- `scripts/build_lightbox.py` writes the assets and the layout to
  `assets/lightbox/lab/` (`build_lab()`); do not edit them by hand.
- The action is the six joints' absolute position targets, in the order
  `shoulder_pan` to `gripper`. Control runs at 60 Hz and physics at 240 Hz, as
  in the Newton examples in `examples/`.

## Options

Every script uses Isaac Lab's own CLI:

| Option       | Values                                                                                                                                                        |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `physics=`   | `isaacsim_physx` (default, needs Isaac Sim), `newton_mjwarp` (kit-less, also runs on a local CPU)                                                             |
| `--viz`      | `none`, `viser` (browser, port 8080), `kit` (Isaac Sim GUI; needs a display, VNC on the cloud), `newton_gl` (needs a display); comma-separate to open several |
| `--device`   | `cpu`, `cuda:0`                                                                                                                                               |
| `--num_envs` | number of parallel environments                                                                                                                               |

## Scripts

| Script                                                 | Purpose                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/smoke.py`                                     | holds the arm in its initial pose and lets the tiles settle, then checks that the arm drifts < 2 mm and the tiles move < 1 mm; `--hold` keeps playing for a viewer                                                                                                                                                                                                                                                      |
| `scripts/check_kinematics.py`                          | compares the link poses of the Isaac Lab articulation with the FK of the IK model the policy uses                                                                                                                                                                                                                                                                                                                       |
| `scripts/scripted_rack.py`                             | runs the scripted policy of `examples/lightbox_rack.py` in Isaac Lab, stepping every environment together, and judges the outcome. `--video_dir` records RTX video from `side_cam` and `gripper_cam` (notes 3.11); `--dataset_dir` writes to disk while recording, one npz per environment for `src/data/sim_to_lerobot.py` to turn into a LeRobot dataset (notes 4.4, 4.7), plus `timing.json` with the time per stage |
| `tools/diag_drives.py`, `tools/diag_mass_and_drive.py` | for debugging: inspect the joint drives, masses and centers of mass, and the effect of gravity                                                                                                                                                                                                                                                                                                                          |

## Local CPU (Newton)

```sh
docker run --rm --cpus 4 --memory 8g -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/lab -w /workspace isaaclab3-newton-cpu:develop \
  /opt/IsaacLab/.venv/bin/python lab/scripts/smoke.py --num_envs 4 --device cpu --viz none physics=newton_mjwarp
```

To watch in a browser, add `-p 127.0.0.1:8080:8080`, switch to
`--viz viser --hold`, and open http://localhost:8080.

The image is built from `docker/isaaclab-newton-cpu/Dockerfile`, with Isaac Lab
at `c9f9e22` on `develop`.

## Cloud (SkyPilot, RunPod, Isaac Sim)

Run from the repo root. `.env` must hold `SKYPILOT_DOCKER_PASSWORD` (a GitHub
classic PAT with only `read:packages`).

```sh
ACCEPT_EULA=Y skypilot/isaaclab/lab.sh up          # start, install, run the PhysX smoke test
skypilot/isaaclab/lab.sh run lab/scripts/scripted_rack.py --task Mahjong-Sequence-SO101-v0 --num_envs 4 --viz none
skypilot/isaaclab/lab.sh run lab/scripts/smoke.py --viz none physics=newton_mjwarp   # same machine, Newton instead
skypilot/isaaclab/lab.sh viser lab/scripts/smoke.py --num_envs 4 --hold             # browser: http://localhost:8080
skypilot/isaaclab/lab.sh gui lab/scripts/smoke.py --num_envs 4 --viz kit --hold     # Isaac Sim GUI on the VNC display
skypilot/isaaclab/lab.sh vnc                                                        # watch with TigerVNC
skypilot/isaaclab/lab.sh down
```

### Recording a LeRobot dataset

```sh
skypilot/isaaclab/lab.sh run lab/scripts/scripted_rack.py --task Mahjong-Sequence-SO101-v0 \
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
