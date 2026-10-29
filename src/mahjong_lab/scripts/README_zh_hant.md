# scripts

[English](README.md) | 繁體中文

v1 環境的命令列入口，在 `mahjong/` 以 `python -m mahjong_lab.scripts.<name>`
執行。除了 `tile_viewer.py`，都在 Isaac Lab 的環境執行。每支腳本的用途和起手指令列在[工具](../README_zh_hant.md#工具)表；
它量什麼、印出和寫出什麼、何時要重跑，寫在各自的 docstring。

| 類別                                             | 腳本                                                                                                |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------- |
| 錄製與渲染                                       | `record.py`、`dagger.py`、`capture_faces.py`、`capture_scene.py`、`rerender.py`                     |
| 評估                                             | `serve.py`、`replay_tray.py`、`eval_routes.py`                                                      |
| scripted policy 驗收                             | `smoke.py`、`run_reach.py`、`run_tray.py`、`run_stand.py`、`run_rack.py`                            |
| 幾何檢查，寫出 `assets/scenes/mahjong/*.json`    | `check_reach.py`、`check_grasp.py`、`check_stand_tile.py`、`check_rack.py`、`check_camera_stand.py` |
| 預覽麻將牌，透過 `scripts/mahjong/view_tiles.sh` | `tile_viewer.py`                                                                                    |
| 共用參數，不直接執行                             | `variation_args.py`                                                                                 |
