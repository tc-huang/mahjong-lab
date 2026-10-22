# scripts

English | [繁體中文](README_zh_hant.md)

Standalone tools, run from the repository root. They share no imports with
`src/`, and they run on different interpreters:

- **uv**: files with a PEP 723 header (`# /// script`), as
  `uv run scripts/<folder>/<name>.py`, Python 3.13. uv installs what the header
  lists.
- **Blender**: `blender --background --factory-startup --python scripts/<folder>/<name>.py`.
- **mahjong env**: an existing isolated Python 3.13 environment with
  `mahjong/requirements-mahjong.txt`.
- **`pxr` Python**: a Python with OpenUSD's `pxr`, such as Blender's bundled
  Python.
- **Isaac Sim**: `/isaac-sim/python.sh`, inside the Isaac Sim container.
- **host**: shell scripts, on the host with Docker or ffmpeg.

Each section's scripts are in the folder its heading names; only
`train_lerobot.sh` is in `scripts/` itself. The guide named in each table
explains when and how to run each script.

## SO follower arm

The scripts that build and check the arm sit next to it, in
`assets/robots/so_follower/`; its [guide](../assets/robots/so_follower/README.md)
lists them and how to run them.

## Light box scenes and their objects: `lightbox/`

Guide: [assets/scenes/lightbox](../assets/scenes/lightbox/README.md).

| Script                       | Runs on | Does                                                                          |
| ---------------------------- | ------- | ----------------------------------------------------------------------------- |
| `fetch_bambu_pla_colors.py`  | uv      | fetches Bambu Lab PLA colors, gitignored for their AGPL-3.0                   |
| `build_trays.py`             | uv      | builds the placement trays as STL and USD                                     |
| `build_rack.py`              | uv      | builds the mahjong rack as STL and USD                                        |
| `build_c920.py`              | uv      | draws the Logitech C920 side camera                                           |
| `build_lightbox.py`          | uv      | builds the light box, the foam pad, and the scenes and previews that use them |
| `render_lightbox_blender.py` | Blender | renders color-true previews of the scenes with Cycles                         |

## Mahjong tiles: `mahjong/`

Guide: [assets/objects/mahjong](../assets/objects/mahjong/README.md), section
"Rebuilding and checking". `rebuild_mahjong.py` runs the whole pipeline; the
other scripts are its steps.

| Script                      | Runs on      | Does                                                              |
| --------------------------- | ------------ | ----------------------------------------------------------------- |
| `rebuild_mahjong.py`        | mahjong env  | rebuilds and checks every mahjong asset, offline                  |
| `extract_mahjong_faces.py`  | mahjong env  | extracts the 42 faces from the source photo into textures         |
| `prepare_mahjong_recess.py` | mahjong env  | builds the recessed glyph meshes                                  |
| `build_mahjong_set.py`      | Blender      | writes the per-face USDs and the 144-tile scenes                  |
| `build_mahjong.py`          | Blender      | builds one tile; also the module the other Blender scripts import |
| `render_mahjong_gloss.py`   | Blender      | renders the ink gloss close-ups                                   |
| `check_mahjong.py`          | `pxr` Python | checks one tile's USD                                             |
| `check_mahjong_set.py`      | `pxr` Python | checks the inventory, texture references and compositions         |
| `check_mahjong_recess.py`   | `pxr` Python | checks the 42 recessed meshes and their colliders                 |
| `check_mahjong_textures.py` | mahjong env  | checks the textures against the approved outlines                 |
| `check_mahjong_rebuild.py`  | `pxr` Python | compares two builds, outside the pipeline                         |
| `mahjong_config.py`         | (module)     | palette, inventory and crop coordinates                           |
| `mahjong_recess_mesh.py`    | (module)     | joins the recessed patches to the tile bodies, in Blender         |
| `requirements-mahjong.txt`  |              | the mahjong env's package versions                                |

## Mahjong environment v1: `mahjong/`

Guide: [src/env/mahjong](../src/env/mahjong/README.md).

| Script           | Runs on  | Does                                                                                                  |
| ---------------- | -------- | ----------------------------------------------------------------------------------------------------- |
| `build_scene.py` | uv       | writes `assets/scenes/mahjong/`: the light box scene, the arm wrapper, the 42 tiles and `layout.json` |
| `check_scene.py` | uv       | checks what `build_scene.py` wrote                                                                    |
| `scene/`         | (module) | the scene's parts, assembled by `build_scene.py`                                                      |

## Newton viewers and benchmarks: `newton/`

| Script                      | Runs on | Does                                                                          | Guide                                                                         |
| --------------------------- | ------- | ----------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `newton_view.sh`            | host    | starts a light box or mahjong viewer in the Newton CPU image                  | [src/env/lightbox](../src/env/lightbox/README.md)                             |
| `record_pick_place.sh`      | host    | records scripted pick-and-place episodes in the Newton CPU image              | [src/env/lightbox](../src/env/lightbox/README.md)                             |
| `record_reach.sh`           | host    | records scripted reach episodes in the Newton CPU image                       | [src/env/lightbox](../src/env/lightbox/README.md)                             |
| `benchmark_newton_tasks.sh` | host    | runs every unshelved task's scripted policy headless and prints success rates | [notes](../src/env/lightbox/notes/2026-10-01-sts3215-and-mjwarp.md)           |
| `plot_tray_place.py`        | uv      | plots an TrayRect episode's tile height on MuJoCo C and MuJoCo-Warp           | [notes](../src/env/lightbox/notes/2026-10-01-sts3215-and-mjwarp.md)           |
| `repro_newton_bvh_frame.py` | uv      | reproduces Newton's SolverMuJoCo losing contacts to a stale BVH frame         | [notes](../src/env/lightbox/notes/2026-10-03-gripper-inertia-and-midphase.md) |

## Replays: `replay/`

| Script                       | Runs on   | Does                                           | Guide                                                                                |
| ---------------------------- | --------- | ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| `build_replay_stage.py`      | uv        | bundles recorded episodes as one animated USD  | [src/env/lightbox](../src/env/lightbox/README.md)                                    |
| `render_replay_isaac_sim.py` | Isaac Sim | renders that bundle with RTX                   | [cloud/skypilot/render_replay.yaml](../cloud/skypilot/render_replay.yaml)            |
| `replay_to_usdz.py`          | uv        | packages that bundle as USDZ for AR Quick Look | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#43-ar-預覽實驗中) |

## Training

| Script             | Runs on | Does                                                  | Guide                                                                                |
| ------------------ | ------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `train_lerobot.sh` | host    | trains a LeRobot ACT or PI0 policy on a local dataset | [README](../cloud/skypilot/README.md#train-lerobot-act-or-pi0-on-the-so-101-dataset) |

## Real arm and cameras: `real/`

| Script                     | Runs on | Does                                                                                                               | Guide                                                                                                              |
| -------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| `so_follower_zero_pose.py` | uv      | prints the simulated arm's zero pose and positive directions                                                       | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#41-關節校正) (Traditional Chinese only)         |
| `so_follower_home.py`      | uv      | calibrates a real SO arm, follower or leader, to read the simulator's angles; replaces `lerobot-calibrate`         | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#41-關節校正) (Traditional Chinese only)         |
| `so_follower_read.py`      | uv      | prints a real SO follower's joint angles with torque off, to check the calibration                                 | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#41-關節校正) (Traditional Chinese only)         |
| `calibrate_camera.py`      | uv      | calibrates a webcam's intrinsics at 640 x 480                                                                      | [src/env/lightbox](../src/env/lightbox/README.md#comparing-the-real-cameras)                                       |
| `compare_camera.py`        | uv      | overlays a live webcam on a dataset frame of it, through the scene's lens                                          | [src/env/lightbox](../src/env/lightbox/README.md#comparing-the-real-cameras)                                       |
| `locate_front_cam.py`      | uv      | finds where the real v1 front_cam stands and points from the A4 checkerboard on the pad, against the simulated one | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#42-相機對照) (Traditional Chinese only)         |
| `rollout_sim_lens.py`      | uv      | runs lerobot-rollout with each camera's frames remapped into its simulated lens                                    | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#44-實機評估尚未實作) (Traditional Chinese only) |
| `touch_pad.py`             | uv      | finds where the real arm stands against the pad from the fixed jaw's tip touched, by hand, on checkerboard corners | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#42-相機對照) (Traditional Chinese only)         |
| `hold_pose.py`             | uv      | holds the real follower at a dataset frame's joint state, closing the servos' sag, then returns it                 | [src/env/lightbox](../src/env/lightbox/README.md#comparing-the-real-cameras)                                       |

## README GIFs: `media/`

Guide: [docker/isaaclab-newton-cpu](../../docker/isaaclab-newton-cpu/README.md#recording-the-gifs).

| Script                  | Runs on                    | Does                                                           |
| ----------------------- | -------------------------- | -------------------------------------------------------------- |
| `record_page.py`        | Playwright container       | records a web viewer page into a `.webm`                       |
| `record_newton_view.sh` | host, Playwright container | records a Newton viewer from one of its camera presets         |
| `to_gif.sh`             | host, ffmpeg               | turns a clip into a GIF under the 1 MB limit, sped up if asked |
| `to_webp.py`            | uv, ffmpeg                 | turns a clip into an animated WebP, a fraction of a GIF's size |

## VLABench: `vlabench/`

Guide: [experiments/vlabench](../experiments/vlabench/README_zh_hant.md#瀏覽官方資料集的麻將回合).

| Script                | Runs on | Does                                                                                                                                                                                                               |
| --------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `mahjong_episodes.py` | uv      | lists the mahjong episodes of VLABench's LeRobot dataset with viewer links, and downloads chosen ones' videos                                                                                                      |
| `finetune_dataset.py` | uv      | builds a local LeRobot dataset of the episodes whose instruction contains `--task`, renamed for LeRobot, its frame ranges fixed and normalized with the authors' pi0.5 stats, for `cloud/skypilot/train_pi05.yaml` |
| `roll_wrap.py`        | uv      | counts, by task, the action chunks whose Euler-angle delta from the state passes pi, for `experiments/vlabench/results/roll_wrap.md`                                                                               |
| `compare_runs.py`     | uv      | compares evaluation runs per track, and draws one episode from each run side by side                                                                                                                               |
