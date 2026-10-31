# scripts

English | [繁體中文](README_zh_hant.md)

The v1 environment's command-line entry points, run from the repository root as
`python -m mahjong_lab.scripts.<name>`. All but `tile_viewer.py` run in
Isaac Lab's environment. The [Tools](../README.md#tools) table lists what
each one is for and a command to start from; each script's docstring says
what it measures, prints and writes, and when to rerun it.

| Kind                                                    | Scripts                                                                                             |
| ------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Record and render                                       | `record.py`, `dagger.py`, `capture_faces.py`, `capture_scene.py`, `rerender.py`                     |
| Evaluate                                                | `serve.py`, `replay_tray.py`, `eval_routes.py`                                                      |
| Scripted policy acceptance                              | `smoke.py`, `run_reach.py`, `run_tray.py`, `run_stand.py`, `run_rack.py`                            |
| Geometry checks, writing `assets/scenes/mahjong/*.json` | `check_reach.py`, `check_grasp.py`, `check_stand_tile.py`, `check_rack.py`, `check_camera_stand.py` |
| Tile preview, through `scripts/mahjong/view_tiles.sh`   | `tile_viewer.py`                                                                                    |
| Shared flags, not run                                   | `variation_args.py`                                                                                 |
