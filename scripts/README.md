# scripts

English | [繁體中文](README_zh_hant.md)

Standalone tools, run from the repository root. They run on different
interpreters. Two import from `src/`:

- `train/lerobot_train_mahjong.py` imports `models.split_camera`; it runs in the
  project's own environment, through `train/train_lerobot.sh`, so it may use
  anything that installs.
- `real/rollout_sim_lens.py` imports `models.split_camera`,
  `data.lerobot_format` and `mahjong_lab.assets` under its own PEP 723
  header, so those modules must keep to what the header installs.
  `tests/test_script_pins.py` checks that the packages it and
  `pyproject.toml` both pin are at one version.

The interpreters:

- **uv**: files with a PEP 723 header (`# /// script`), as
  `uv run scripts/<folder>/<name>.py`, Python 3.13. uv installs what the header
  lists.
- **Blender**: `blender --background --factory-startup --python scripts/<folder>/<name>.py`.
- **mahjong env**: an existing isolated Python 3.13 environment with
  `mahjong/requirements-mahjong.txt`.
- **`pxr` Python**: a Python with OpenUSD's `pxr`, such as Blender's bundled
  Python.
- **Isaac Sim**: `/isaac-sim/python.sh`, inside the Isaac Sim container.
- **project env**: `uv run python scripts/<folder>/<name>.py` in the repository's
  own environment, for the scripts that import `mahjong_lab` or LeRobot.
- **host**: shell scripts, on the host with Docker or ffmpeg.

Each section's scripts are in the folder its heading names. The guide named in each table
explains when and how to run each script.

## SO follower arm

The scripts that build and check the arm sit next to it, in
`assets/robots/so_follower/`; its [guide](../assets/robots/so_follower/README.md)
lists them and how to run them.

## Light box props: `lightbox/`

Guides: [placement trays](../assets/objects/tray/README.md),
[mahjong rack](../assets/objects/rack/README.md).

| Script                      | Runs on | Does                                                                                        |
| --------------------------- | ------- | ------------------------------------------------------------------------------------------- |
| `fetch_bambu_pla_colors.py` | uv      | fetches Bambu Lab PLA colors to choose render colors by, into `outputs/` for their AGPL-3.0 |
| `build_trays.py`            | uv      | builds the placement trays as STL and USD                                                   |
| `build_rack.py`             | uv      | builds the mahjong rack as STL and USD                                                      |
| `build_c920.py`             | uv      | draws the Logitech C920, front_cam's camera                                                 |

## Mahjong tiles: `mahjong/`

Guide: [assets/objects/mahjong](../assets/objects/mahjong/README.md), section
"Rebuilding and checking". `rebuild_mahjong.py` runs the whole pipeline; the
other scripts are its steps.

| Script                      | Runs on      | Does                                                                     |
| --------------------------- | ------------ | ------------------------------------------------------------------------ |
| `rebuild_mahjong.py`        | mahjong env  | rebuilds and checks every mahjong asset, offline                         |
| `extract_mahjong_faces.py`  | mahjong env  | extracts the 42 faces from the source photo into textures                |
| `prepare_mahjong_recess.py` | mahjong env  | builds the recessed glyph meshes                                         |
| `build_mahjong_set.py`      | Blender      | writes the per-face USDs and the 144-tile scenes                         |
| `build_mahjong.py`          | Blender      | builds one tile; also the module the other Blender scripts import        |
| `render_mahjong_gloss.py`   | Blender      | renders the ink gloss close-ups                                          |
| `check_mahjong.py`          | `pxr` Python | checks one tile's USD                                                    |
| `check_mahjong_set.py`      | `pxr` Python | checks the inventory, texture references and compositions                |
| `check_mahjong_recess.py`   | `pxr` Python | checks the 42 recessed meshes and their colliders                        |
| `check_mahjong_textures.py` | mahjong env  | checks the textures against the approved outlines                        |
| `check_mahjong_rebuild.py`  | `pxr` Python | compares two builds, outside the pipeline                                |
| `mahjong_config.py`         | (module)     | palette, inventory and crop coordinates                                  |
| `mahjong_recess_mesh.py`    | (module)     | joins the recessed patches to the tile bodies, in Blender                |
| `requirements-mahjong.txt`  |              | the mahjong env's package versions                                       |
| `view_tiles.sh`             | host         | starts the tile viewer in the Newton CPU image, on http://localhost:8080 |

## Mahjong environment v1: `mahjong/`

Guide: [src/mahjong_lab](../src/mahjong_lab/README.md).

| Script           | Runs on  | Does                                                                                                  |
| ---------------- | -------- | ----------------------------------------------------------------------------------------------------- |
| `build_scene.py` | uv       | writes `assets/scenes/mahjong/`: the light box scene, the arm wrapper, the 42 tiles and `layout.json` |
| `check_scene.py` | uv       | checks what `build_scene.py` wrote                                                                    |
| `scene/`         | (module) | the scene's parts, assembled by `build_scene.py`                                                      |

## v0

v0's Newton viewers and benchmarks (`newton/`), its replays (`replay/`),
`lightbox/build_lightbox.py`, `lightbox/render_lightbox_blender.py` and
`media/record_newton_view.sh` are archived with v0 in
[archive/v0/scripts](../archive/v0/README.md).

## Training: `train/`

| Script                     | Runs on                                            | Does                                                                                                           | Guide                                                                  |
| -------------------------- | -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `train_lerobot.sh`         | host                                               | trains a LeRobot policy, ACT, PI0, PI0.5, SmolVLA or Multi-Task DiT, on the local dataset `DATASET_ROOT` names | [README](../archive/cloud/skypilot/README.md#train-lerobot-act-or-pi0) |
| `lerobot_train_mahjong.py` | host, for split-camera checkpoints or MPS training | registers the split-camera processor and applies MPS gradient clipping and checkpoint memory fixes             | [README](../archive/cloud/skypilot/README.md#train-pi05)               |

`train_lerobot.sh` prints the `lerobot-train` command it runs to its log, one argument a line, a `--key=value` given twice shown as the last. `PRINT_COMMAND=1` prints it and runs nothing, and `TRAIN_UNAME=Linux` resolves it as a GPU host does, from a Mac. `RESUME_FROM=<train_config.json or Hub repo>` resumes a run, with the checkpoint's config in place of the presets.

## Offline analysis: `analysis/`

Run in the project env. The [analysis guide](analysis/README.md) lists each
probe and summary, what it reads and how to read its numbers.

## Evaluation on Newton CPU: `eval/`

Guide: the script's docstring.

| Script               | Runs on              | Does                                                                                                                                        |
| -------------------- | -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `newton_parallel.py` | uv, host with Docker | evaluates a policy in parallel CPU-image containers of one environment each, a lerobot-eval against each, and merges their `episodes.jsonl` |

## Real arm and cameras: `real/`

| Script                     | Runs on | Does                                                                                                               | Guide                                                                                                              |
| -------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| `so_follower_zero_pose.py` | uv      | prints the simulated arm's zero pose and positive directions                                                       | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#41-關節校正) (Traditional Chinese only)         |
| `so_follower_home.py`      | uv      | calibrates a real SO arm, follower or leader, to read the simulator's angles; replaces `lerobot-calibrate`         | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#41-關節校正) (Traditional Chinese only)         |
| `so_follower_read.py`      | uv      | prints a real SO follower's joint angles with torque off, to check the calibration                                 | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#41-關節校正) (Traditional Chinese only)         |
| `calibrate_camera.py`      | uv      | calibrates a webcam's intrinsics at 640 x 480                                                                      | [real](real/README.md#comparing-the-real-cameras)                                                                  |
| `compare_camera.py`        | uv      | overlays a live webcam on a dataset frame of it, through the scene's lens                                          | [real](real/README.md#comparing-the-real-cameras)                                                                  |
| `locate_front_cam.py`      | uv      | finds where the real v1 front_cam stands and points from the A4 checkerboard on the pad, against the simulated one | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#42-相機對照) (Traditional Chinese only)         |
| `rollout_sim_lens.py`      | uv      | runs lerobot-rollout, optionally remapping each camera's frames into its simulated lens                            | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#44-實機評估尚未實作) (Traditional Chinese only) |
| `touch_pad.py`             | uv      | finds where the real arm stands against the pad from the fixed jaw's tip touched, by hand, on checkerboard corners | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#42-相機對照) (Traditional Chinese only)         |
| `hold_pose.py`             | uv      | holds the real follower at a dataset frame's joint state, closing the servos' sag, then returns it                 | [real](real/README.md#comparing-the-real-cameras)                                                                  |

## README GIFs: `media/`

Guide: [docker/isaaclab-newton-cpu](https://github.com/tc-huang/isaac-lab-notes/blob/main/docker/isaaclab-newton-cpu/README.md#recording-the-gifs).

| Script           | Runs on              | Does                                                           |
| ---------------- | -------------------- | -------------------------------------------------------------- |
| `record_page.py` | Playwright container | records a web viewer page into a `.webm`                       |
| `to_gif.sh`      | host, ffmpeg         | turns a clip into a GIF under the 1 MB limit, sped up if asked |
| `to_webp.py`     | uv, ffmpeg           | turns a clip into an animated WebP, a fraction of a GIF's size |

## VLABench: `vlabench/`

Guide: [experiments/vlabench](../experiments/vlabench/dataset.md#browsing-the-official-datasets-mahjong-episodes).

| Script                | Runs on | Does                                                                                                                                                                                                           |
| --------------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mahjong_episodes.py` | uv      | lists the mahjong episodes of VLABench's LeRobot dataset with viewer links and their total, downloads chosen ones' videos, and renders one as a WebP                                                           |
| `finetune_dataset.py` | uv      | builds a local LeRobot dataset of the episodes whose instruction contains `--task`, renamed for LeRobot, its frame ranges fixed and normalized with the authors' pi0.5 stats, for `cloud/jobs/train_pi05.yaml` |
| `roll_wrap.py`        | uv      | counts, by task, the action chunks whose Euler-angle delta from the state passes pi, for `experiments/vlabench/results/roll_wrap.md`                                                                           |
| `compare_runs.py`     | uv      | compares evaluation runs per track, and draws one episode from each run side by side                                                                                                                           |
