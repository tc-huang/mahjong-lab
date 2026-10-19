# 麻將模擬環境 v1

[English](README.md) | 繁體中文

> [!NOTE]
> v1 取代 [`src/env/lightbox`](../lightbox/README_zh_hant.md)（以下稱 v0）的 Reach task。v1 已經在本機通過驗收，v0 之後另外用一個 commit 刪除。這份 README 是概要，每個決定和它的出處記在 [`docs/`](#文件) 的各份文件。

SO-101 在燈箱裡依指令處理麻將牌：停在指定的牌上方（Reach）、夾起放進托盤（托盤）、把牌立起來（立牌）、立起來再放進牌架（牌架）。擺牌、觀測與成功判定都寫在 Isaac Lab 的 task 裡，物理引擎可選 PhysX 或 Newton MuJoCo-Warp，示範資料由 scripted policy 產生。

## Task 總覽

四種 task 共用同一個燈箱場景、同一套擺牌與觀測（六個關節角度、`front_cam`、`gripper_cam`），控制頻率 30 Hz。

| Task  | Task ID                                                                                                                                                                   | 指令                                                | 時限                      | 成功                                                  |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- | ------------------------- | ----------------------------------------------------- |
| Reach | `Mahjong-Reach{N}-SO101-v1`（N = 1 到 17），以及牌面集合版 `Reach7V0Faces`、`Reach7TwosFaces`、`Reach5SharedFaces`                                                        | `Point at the {name} tile.`                         | 10 s                      | 夾爪固定側的尖點停在目標牌面上方 -1 到 10 mm，1 s     |
| 托盤  | `Mahjong-Tray7TwosFaces-SO101-v1`、`Mahjong-Tray1RedFaces-SO101-v1`                                                                                                       | `Pick up the {name} tile and place it in the tray.` | 20 s                      | 牌平放進凹槽、夾爪放手，1 s                           |
| 立牌  | `Mahjong-Stand7TwosFaces-SO101-v1`                                                                                                                                        | `Stand the {name} tile up.`                         | 45 s                      | 牌立在立牌點、字面朝向手臂、不在手中，1 s             |
| 牌架  | `Mahjong-StandRack7TwosFaces-SO101-v1`、`Mahjong-StandRack1RedFaces-SO101-v1`；從牌已立在立牌點開始的 `Mahjong-Rack7TwosFaces-SO101-v1`、`Mahjong-Rack1RedFaces-SO101-v1` | `Put the {name} tile in the rack.`                  | 70 s；從立牌點開始的 25 s | 牌放進牌架靠端擋那一格、字面朝 `front_cam`、放手，1 s |

失敗條件：推動別張牌超過 1 mm、停在錯的牌上（Reach）、牌在途中掉落（托盤、立牌、牌架），或逾時。每種 task 的完整定義見[文件](#文件)。

## 狀態

| 項目                                  | 狀態                                                                                                                                                                                                                                                                                                                                                  |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 第 1 到 11 階段                       | 完成；在本機 Docker（Newton MuJoCo-Warp、CPU）驗證，見[驗收結果](docs/implementation_zh_hant.md#驗收結果)                                                                                                                                                                                                                                             |
| PhysX（Isaac Sim）                    | 第 13.5 階段在雲端 A40 上通過：測試與 `smoke.py` 都和 Newton 一樣通過，見[驗收結果](docs/implementation_zh_hant.md#驗收結果)                                                                                                                                                                                                                          |
| GPU 效能                              | 還沒量；每種牌面的張數等它決定                                                                                                                                                                                                                                                                                                                        |
| Scripted policy                       | 第 19 階段修正後在 Newton 和 PhysX 上都通過：17 個 N、136 個回合全部成功（PhysX 修正前 119/136），見[驗收結果](docs/implementation_zh_hant.md#驗收結果)                                                                                                                                                                                               |
| 錄製                                  | 第 21 到 26 階段完成，本機 Newton 與雲端 PhysX 都端到端驗證，見[錄製](docs/recording_zh_hant.md)                                                                                                                                                                                                                                                      |
| 托盤 task                             | 第 31 到 47 階段：Tray7TwosFaces、Tray1RedFaces 的 task、scripted policy 與錄製；PhysX 上目標擺滿整塊墊子 128/128；資料集 [`mahjong_v1_tray07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos)、[`mahjong_v1_tray01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray01_red)，見[錄製](docs/recording_zh_hant.md) |
| 立牌 task                             | 2026-10-12：Stand7TwosFaces 的 task 與 scripted policy；目標擺滿整塊墊子、任何朝向，本機 Newton 上 78/80 成功；PhysX 與錄製還沒做，見[立牌 task](docs/stand_zh_hant.md)                                                                                                                                                                               |
| `top_cam`、評估、domain randomization | 還沒開始，見[待討論](docs/implementation_zh_hant.md#待討論)                                                                                                                                                                                                                                                                                           |
| v0                                    | 還在 `src/env/lightbox`，之後另一個 commit 刪除                                                                                                                                                                                                                                                                                                       |

## 使用方式

### 執行 task

在 Isaac Lab 的 Python 環境裡安裝本專案。只裝 `env` 套件、不動 Isaac Lab 的依賴；Isaac Lab 的 CLI 透過 entry point `isaaclab.tasks` 找到這些 task。本機沒有 CUDA 時，用 [`docker/isaaclab-newton-cpu`](../../../docker/isaaclab-newton-cpu/README_zh_hant.md) 的映像檔（`docker build -t isaaclab3-newton-cpu:c9f9e22 docker/isaaclab-newton-cpu`），Isaac Lab 在 `/opt/IsaacLab`。

```bash
uv pip install --python /opt/IsaacLab/.venv/bin/python --no-deps -e .
isaaclab list_envs   # Mahjong-Reach1-SO101-v1 to Mahjong-Reach17-SO101-v1
isaaclab zero_agent --task Mahjong-Reach5-SO101-v1 --num_envs 2 --device cpu physics=newton_mjwarp
```

不加 `physics=` 時用預設的 PhysX，要有 Isaac Sim。在程式裡：

```python
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import env.mahjong.tasks  # registers the tasks

cfg = load_cfg_from_registry("Mahjong-Reach5-SO101-v1", "env_cfg_entry_point")
cfg = resolve_presets(cfg, ("newton_mjwarp",))
cfg.scene.num_envs = 2
cfg.sim.device = "cpu"
env = ManagerBasedRLEnv(cfg)
obs, extras = env.reset()
```

`obs["policy"]` 是六個關節角度，`obs["images"]` 有 `front_cam` 和 `gripper_cam`，`obs["task"]` 是目標牌面的編號；`extras["instruction"]` 是每個 env 的指令。回合怎麼結束，用 `env.termination_manager.get_term(name)` 查 `success`、`pushed`、`wrong_tile`、`time_out`。

### 工具

| 用途                 | 指令                                                                                                                                                                                | 環境          |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| 重建場景資產         | `uv run scripts/mahjong/build_scene.py`，再 `uv run scripts/mahjong/check_scene.py`                                                                                                 | uv（PEP 723） |
| 驗證支架不被手臂碰到 | `python -m env.mahjong.tools.check_stand`，6 顆 CPU 約 17 分鐘；空隙小於 1 cm 時 exit 1；相機、墊子、手臂或規劃改了要重跑                                                           | Isaac Lab     |
| 驗證搆得到的半徑     | `python -m env.mahjong.tools.check_reach`；墊子或手臂改了，加 `--write assets/scenes/mahjong/reach.json` 重量                                                                       | Isaac Lab     |
| 驗收                 | `python -m env.mahjong.tools.smoke --envs 4`；PhysX 加 `--physics isaacsim_physx --device cuda:0`                                                                                   | Isaac Lab     |
| Scripted policy 驗收 | `python -m env.mahjong.tools.run_scripted --envs 4 --episodes 2`；PhysX 同上加參數。錄製前用同樣的 `--faces`、`--start-offset-deg`、`--perturb` 不渲染試跑，看結束方式和 `clear mm` | Isaac Lab     |
| 效能                 | `isaaclab benchmark runtime --task Mahjong-Reach17-SO101-v1 --device cpu physics=newton_mjwarp`                                                                                     | Isaac Lab     |
| 錄製資料集           | `python -m env.mahjong.tools.record --episodes 1000 --root dataset/mahjong_v1`，見[錄製](docs/recording_zh_hant.md)                                                                 | Isaac Lab     |
| 驗證夾取搆得到的範圍 | `python -m env.mahjong.tools.check_grasp`；墊子、托盤、手臂或抓法改了，加 `--write assets/scenes/mahjong/grasp.json` 重量，`--stride` 調格點                                        | Isaac Lab     |
| 托盤 task 驗收       | `python -m env.mahjong.tools.run_tray --envs 4 --episodes 2`；Newton 上加 `--pick-only`，放牌的驗收要 PhysX（`--physics isaacsim_physx --device cuda:0`）                           | Isaac Lab     |
| 驗證立牌點           | `python -m env.mahjong.tools.check_stand_tile`；立牌點、墊子、手臂或立牌動作改了，加 `--write assets/scenes/mahjong/stand.json` 重量                                                | Isaac Lab     |
| 立牌 task 驗收       | `python -m env.mahjong.tools.run_stand --envs 4 --episodes 2`；PhysX 同上加參數                                                                                                     | Isaac Lab     |

### 測試

純邏輯的測試在 uv 環境跑，需要 Isaac Lab 的會自動跳過；那些在 Docker 裡跑：

```bash
uv run pytest tests/test_mahjong_*.py
docker run --rm -v "$PWD":/work:ro -w /work --entrypoint bash isaaclab3-newton-cpu:c9f9e22 -c '
  uv pip install -q --python /opt/IsaacLab/.venv/bin/python --no-deps -e /work
  uv pip install -q --python /opt/IsaacLab/.venv/bin/python pytest
  /opt/IsaacLab/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_mahjong_*.py'
```

需要 Isaac Lab 的測試預設用 Newton MuJoCo-Warp 和 CPU。在裝了 Isaac Sim、有 GPU 的環境換成 PhysX：`pytest tests/test_mahjong_*.py --physics isaacsim_physx --device cuda:0`；Kit 由 Isaac Lab 的 `launch_simulation` 視需要啟動，整個測試行程只啟動一次。

## 範圍

| 項目                 | 決定                                                                                                                                        |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Task                 | Reach、放進托盤的[托盤 task](docs/tray_zh_hant.md)、[立牌 task](docs/stand_zh_hant.md)、立起來再放進牌架的[牌架 task](docs/rack_zh_hant.md) |
| 模擬器               | 只用 Isaac Lab，物理引擎可選 PhysX（`physics=isaacsim_physx`）或 Newton MuJoCo-Warp（`physics=newton_mjwarp`）                              |
| Newton 原生版        | 不再維護；本機 CPU 改用 Isaac Lab 的 `newton_mjwarp`                                                                                        |
| Isaac Lab            | 維持 develop `c9f9e22c613c3646ba538352de46cbd170560770`                                                                                     |
| 錄製                 | Isaac Lab 的 HDF5 轉成 LeRobot，每個 N 一個資料集，見[錄製](docs/recording_zh_hant.md)                                                      |
| 評估                 | 先不做，見[待討論](docs/implementation_zh_hant.md#待討論)                                                                                   |
| Domain randomization | 先不做                                                                                                                                      |
| Reward               | 不做                                                                                                                                        |

## 文件

| 文件                                               | 內容                                                                          |
| -------------------------------------------------- | ----------------------------------------------------------------------------- |
| [Reach task 與場景](docs/reach_zh_hant.md)         | 成功與失敗、擺牌、牌名、觀測；燈箱、相機取景、牌的接觸參數                    |
| [Scripted policy](docs/scripted_policy_zh_hant.md) | 產生示範的規劃方式、懸停擾動（DART），以及伺服在重力下的下垂與前饋補償        |
| [托盤 task](docs/tray_zh_hant.md)                  | 夾取與放牌的定義、斜夾、修正示範（detour）、模擬裡的 DAgger、驗收結果與限制   |
| [立牌 task](docs/stand_zh_hant.md)                 | 立牌點、平放與重夾、翻起與放手、驗收結果與限制                                |
| [牌架 task](docs/rack_zh_hant.md)                  | 7 槽牌架與它的位置、放好的判定、從立牌點開始的子 task、scripted policy 的設計 |
| [錄製](docs/recording_zh_hant.md)                  | HDF5 到 LeRobot 的錄製流程、公開資料集、GPU 記憶體與磁碟的實測                |
| [程式架構與參數來源](docs/design_zh_hant.md)       | 設計原則、檔案結構、每個參數的出處、套用的 Isaac Lab 慣例、Python 環境        |
| [實作順序與驗收](docs/implementation_zh_hant.md)   | 53 個階段的實作與驗證、Newton 與 PhysX 上的驗收結果、待討論的事               |

用這個環境做的訓練與評估實驗，見 [experiments/mahjong](../../../experiments/mahjong/README_zh_hant.md)。
