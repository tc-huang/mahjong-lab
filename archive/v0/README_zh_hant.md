# archive/v0

[English](README.md) | 繁體中文

v0 是第一版燈箱環境（2026-10-01 到 10-05），2026-10-22 封存，由 [v1](../../src/env/mahjong/README_zh_hant.md) 取代。檔案保持原樣，讓紀錄完整；這裡的東西都不會從 `main` 執行。

## 目錄

目錄結構和 `mahjong/` 相同：原本在 `mahjong/<路徑>` 的檔案，現在在 `archive/v0/<路徑>`。

| 路徑                                                               | 內容                                                                                                    |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------- |
| `src/env/lightbox/`                                                | v0 的套件 `env.lightbox`：Newton 與 Isaac Lab 任務、policy、紀錄                                        |
| `assets/scenes/lightbox/`                                          | v0 的場景與設計文件                                                                                     |
| `scripts/newton/`、`scripts/replay/`                               | Newton viewer 與 benchmark；錄製 episode 的回放                                                         |
| `scripts/lightbox/build_lightbox.py`、`render_lightbox_blender.py` | 產生與算圖 v0 場景的腳本                                                                                |
| `scripts/media/record_newton_view.sh`                              | 為 README 的 GIF 錄 Newton viewer                                                                       |
| `cloud/skypilot/render_replay.yaml`                                | 用 Isaac Sim RTX 算回放的畫面                                                                           |
| `cloud/skypilot/isaaclab/lab.sh`、`lab.yaml`                       | `lab.sh` 拿掉 v0 的 `eval` 與 `convert` 之前的副本                                                      |
| `src/models/dummy/`                                                | 不看 observation 的 LeRobot policy，用來做 smoke test；v1 沒用過，2026-10-23 移到這裡                   |
| `src/data/sim_to_lerobot.py`                                       | 把 v0 Newton 錄的 npz 轉成資料集；單位與 features 在 2026-10-23 拆到 v1 的 `src/data/lerobot_format.py` |
| `tests/`                                                           | v0 的測試，以及 v1 接手的模組的測試副本                                                                 |
| `ar_preview_zh_hant.md`                                            | 把錄下的回合做成 AR 預覽；原本是實機紀錄的 4.3 節，2026-10-23 移到這裡                                  |

實驗紀錄留在 [experiments/mahjong](../../experiments/mahjong/README_zh_hant.md)（`v0_*.md`）。

## 改了什麼、沒改什麼

- 內容沒有改，只有 Markdown 連結和 USD 的資產路徑改成指向目標的新位置，讓文件和場景還能打開。場景引用的手臂、牌、托盤和相機在 `mahjong/assets/`，會隨 v1 繼續變動。
- 文字、程式和指令裡寫的路徑是原本的位置，相對於 `mahjong/`；在前面加上 `archive/v0/` 就能在這裡找到。
- `env.lightbox` 已經不在 import path 上，pytest、mypy 和 ruff 都會跳過這個目錄。

## 執行 v0

checkout `c1f021e`，也就是 v0 還在原位的最後一個 commit，再照當時的文件在 `mahjong/` 執行：

```sh
git checkout c1f021e
cd mahjong
```

## v1 接手的部分

v1 還在用的三個 v0 模組，已經複製或拆分到 `src/` 裡；這裡的原檔沒有改：

| v0                                             | v1                           |
| ---------------------------------------------- | ---------------------------- |
| `src/env/lightbox/split_camera.py`             | `src/models/split_camera.py` |
| `src/env/lightbox/lerobot_plugin/`             | `src/env/lerobot_plugin/`    |
| `src/data/sim_to_lerobot.py` 的單位與 features | `src/data/lerobot_format.py` |

v0 和 v1 共用的工具留在原處：`scripts/lightbox/build_trays.py`、`build_rack.py`、`build_c920.py`、`fetch_bambu_pla_colors.py`。
