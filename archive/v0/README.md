# archive/v0

English | [繁體中文](README_zh_hant.md)

v0, the first light box environment (2026-10-01 to 10-05), archived on
2026-10-22. [v1](../../src/mahjong_lab/README.md) replaces it. The files are
kept as they were, so the record stays whole; nothing here runs from `main`.

## Layout

The tree mirrors `mahjong/`: a file that was at `mahjong/<path>` is at
`archive/v0/<path>`.

| Path                                                               | What                                                                                                                                 |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| `src/env/lightbox/`                                                | the v0 package, `env.lightbox`: Newton and Isaac Lab tasks, policies, notes                                                          |
| `assets/scenes/lightbox/`                                          | the v0 scenes and their design docs                                                                                                  |
| `scripts/newton/`, `scripts/replay/`                               | Newton viewers and benchmarks; replays of recorded episodes                                                                          |
| `scripts/lightbox/build_lightbox.py`, `render_lightbox_blender.py` | the builder and renderer of the v0 scenes                                                                                            |
| `scripts/media/record_newton_view.sh`                              | records a Newton viewer for the README GIFs                                                                                          |
| `cloud/skypilot/render_replay.yaml`                                | renders a replay with Isaac Sim RTX                                                                                                  |
| `cloud/skypilot/isaaclab/lab.sh`, `lab.yaml`                       | copies from before `lab.sh` lost v0's `eval` and `convert`                                                                           |
| `src/models/dummy/`                                                | a LeRobot policy that ignores its observations, for smoke tests; v1 never used it, so it moved here on 2026-10-23                    |
| `src/data/sim_to_lerobot.py`                                       | the converter of v0's Newton npz episodes; its units and features went to v1's `src/data/lerobot_format.py` on 2026-10-23            |
| `tests/`                                                           | v0's tests, and copies of those of the modules v1 took over                                                                          |
| `ar_preview_zh_hant.md`                                            | the AR preview of a recorded episode, section 4.3 of the real-arm record until it moved here on 2026-10-23; Traditional Chinese only |

The experiment records stay in
[experiments/mahjong](../../experiments/mahjong/README.md) (`v0_*.md`).

## What changed and what did not

- Contents are unchanged, but for Markdown links and USD asset paths, which
  point at their targets' new places so the docs and scenes still open. The
  scenes reference the arm, tiles, trays and camera in `mahjong/assets/`,
  which keep changing with v1.
- Paths written in the text, the code and the commands are those of the
  original layout, relative to `mahjong/`; add `archive/v0/` to find them
  here.
- `env.lightbox` is not on the import path any more, and pytest, mypy and
  ruff skip this directory.

## Running v0

Check out `c1f021e`, the last commit with v0 in place, and follow its docs
from `mahjong/`:

```sh
git checkout c1f021e
cd mahjong
```

## What v1 took over

v1 kept using three v0 modules, copied or split out into `src/`; the
originals here are unchanged:

| v0                                                   | v1                           |
| ---------------------------------------------------- | ---------------------------- |
| `src/env/lightbox/split_camera.py`                   | `src/models/split_camera.py` |
| `src/env/lightbox/lerobot_plugin/`                   | `src/env/lerobot_plugin/`    |
| `src/data/sim_to_lerobot.py`, its units and features | `src/data/lerobot_format.py` |

Tools v0 shared with v1 stayed where they were: `scripts/lightbox/build_trays.py`,
`build_rack.py`, `build_c920.py` and `fetch_bambu_pla_colors.py`.
