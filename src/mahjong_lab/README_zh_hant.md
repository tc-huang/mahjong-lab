# 麻將模擬環境 v1

[English](README.md) | 繁體中文

> [!NOTE]
> v1 取代 [`archive/v0/src/env/lightbox`](../../archive/v0/src/env/lightbox/README_zh_hant.md)（以下稱 v0）的 Reach task。v1 已經在本機通過驗收，v0 已封存在 [`archive/v0`](../../archive/v0/README_zh_hant.md)。這份 README 是概要，每個決定和它的出處記在 [`docs/`](#文件) 的各份文件。

SO-101 在燈箱裡依指令處理麻將牌：停在指定的牌上方（Reach）、夾起放進托盤（托盤）、把牌立起來（立牌）、立起來再放進牌架（牌架）。擺牌、觀測與成功判定都寫在 Isaac Lab 的 task 裡，物理引擎可選 PhysX 或 Newton MuJoCo-Warp，示範資料由 scripted policy 產生。

## Task 總覽

四種 task 共用同一個燈箱場景、同一套擺牌與觀測（六個關節角度、`front_cam`、`gripper_cam`），控制頻率 30 Hz。

| Task  | Task ID                                                                                                                                                                   | 指令                                                | 時限                      | 成功                                                                      |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- | ------------------------- | ------------------------------------------------------------------------- |
| Reach | `Mahjong-Reach{N}-SO101-v1`（N = 1 到 17），以及牌面集合版 `Reach7V0Faces`、`Reach7TwosFaces`、`Reach5SharedFaces`、`Reach1RedFaces`                                      | `Point at the {name} tile.`                         | 10 s                      | 夾爪固定側的尖點停在目標牌面上方 -1 到 10 mm，1 s                         |
| 托盤  | `Mahjong-Tray7TwosFaces-SO101-v1`、`Mahjong-Tray1RedFaces-SO101-v1`                                                                                                       | `Pick up the {name} tile and place it in the tray.` | 20 s                      | 牌平放進凹槽、夾爪放手，1 s                                               |
| 立牌  | `Mahjong-Stand7TwosFaces-SO101-v1`、`Mahjong-Stand1RedFaces-SO101-v1`                                                                                                     | `Stand the {name} tile up.`                         | 45 s                      | 牌立在立牌點、字面朝向手臂、不在手中，1 s                                 |
| 牌架  | `Mahjong-StandRack7TwosFaces-SO101-v1`、`Mahjong-StandRack1RedFaces-SO101-v1`；從牌已立在立牌點開始的 `Mahjong-Rack7TwosFaces-SO101-v1`、`Mahjong-Rack1RedFaces-SO101-v1` | `Put the {name} tile in the rack.`                  | 70 s；從立牌點開始的 25 s | 牌放進牌架靠端擋那一格、字面朝 `front_cam`，字頭朝上或朝下都算，放開，1 s |

失敗條件：推動牌超過 1 mm（托盤、立牌不計目標本身）、停在錯的牌上（Reach）、牌在途中掉落（托盤、立牌、牌架），或逾時。每種 task 的完整定義、成功與失敗，以及場景的差異，以程式碼為準寫在 [tasks](tasks/README_zh_hant.md)。

## 狀態

| 項目                 | 狀態                                                                                                                                                                                                                                                                                                                                                  |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 第 1 到 11 階段      | 完成；在本機 Docker（Newton MuJoCo-Warp、CPU）驗證，見[驗收結果](docs/implementation_zh_hant.md#驗收結果)                                                                                                                                                                                                                                             |
| PhysX（Isaac Sim）   | 第 13.5 階段在雲端 A40 上通過：測試與 `smoke.py` 都和 Newton 一樣通過，見[驗收結果](docs/implementation_zh_hant.md#驗收結果)                                                                                                                                                                                                                          |
| GPU 效能             | 錄製時在雲端 A40 上量過，見[錄製](docs/recording_zh_hant.md)                                                                                                                                                                                                                                                                                          |
| Scripted policy      | 第 19 階段修正後在 Newton 和 PhysX 上都通過：17 個 N、136 個回合全部成功（PhysX 修正前 119/136），見[驗收結果](docs/implementation_zh_hant.md#驗收結果)                                                                                                                                                                                               |
| 錄製                 | 第 21 到 26 階段完成，本機 Newton 與雲端 PhysX 都端到端驗證，見[錄製](docs/recording_zh_hant.md)                                                                                                                                                                                                                                                      |
| 托盤 task            | 第 31 到 47 階段：Tray7TwosFaces、Tray1RedFaces 的 task、scripted policy 與錄製；PhysX 上目標擺滿整塊墊子 128/128；資料集 [`mahjong_v1_tray07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos)、[`mahjong_v1_tray01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray01_red)，見[錄製](docs/recording_zh_hant.md) |
| 立牌 task            | 2026-10-12：Stand7TwosFaces 的 task 與 scripted policy；目標擺滿整塊墊子、任何朝向，本機 Newton 上 78/80 成功；2026-10-20：Stand1RedFaces、托盤示範的繞路、vary、起始靜止選項與錄製（`record.py --task stand`）；2026-10-26：牌立起時不分上下；見[立牌 task](docs/stand_zh_hant.md)                                                                   |
| 牌架 task            | 2026-10-11 到 10-26：StandRack 與 Rack 的 task、scripted policy 與錄製（`record.py --task stand_rack`、`--task rack`）；資料集 [`mahjong_v1_standrack07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_standrack07_twos) 等，見[牌架 task](docs/rack_zh_hant.md)                                                                          |
| 評估                 | `tools/serve.py` 把 reach、托盤、StandRack 與 Rack task 交給 lerobot-eval（`lerobot_plugin/`、`remote/`），`--stratify` 讓每種牌面一樣多                                                                                                                                                                                                              |
| Domain randomization | 托盤 task 的手臂、`front_cam`、托盤移動（`tasks/tray/variation.py`），其他的還沒有                                                                                                                                                                                                                                                                    |
| `top_cam`            | 還沒開始，見[待討論](docs/implementation_zh_hant.md#待討論)                                                                                                                                                                                                                                                                                           |
| v0                   | 已封存在 `archive/v0/`                                                                                                                                                                                                                                                                                                                                |

## 使用方式

### 執行 task

在 Isaac Lab 的 Python 環境裡安裝本專案。只裝 `mahjong_lab` 套件、不動 Isaac Lab 的依賴；Isaac Lab 的 CLI 透過 entry point `isaaclab.tasks` 找到這些 task。本機沒有 CUDA 時，用 [`docker/isaaclab-newton-cpu`](../../../docker/isaaclab-newton-cpu/README_zh_hant.md) 的映像檔（`docker build -t isaaclab3-newton-cpu:v3.0.0 ../docker/isaaclab-newton-cpu`），Isaac Lab 在 `/opt/IsaacLab`。

```bash
uv pip install --python /opt/IsaacLab/.venv/bin/python --no-deps -e .
isaaclab list_envs   # 21 Mahjong-Reach, 2 Tray, 2 Stand, 2 StandRack and 2 Rack tasks
isaaclab zero_agent --task Mahjong-Reach5-SO101-v1 --num_envs 2 --device cpu physics=newton_mjwarp
```

不加 `physics=` 時用預設的 PhysX，要有 Isaac Sim。在程式裡：

```python
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import mahjong_lab.tasks  # registers the tasks

cfg = load_cfg_from_registry("Mahjong-Reach5-SO101-v1", "env_cfg_entry_point")
cfg = resolve_presets(cfg, ("newton_mjwarp",))
cfg.scene.num_envs = 2
cfg.sim.device = "cpu"
env = ManagerBasedRLEnv(cfg)
obs, extras = env.reset()
```

`obs["policy"]` 是六個關節角度，`obs["images"]` 有 `front_cam` 和 `gripper_cam`；`extras["instruction"]` 是每個 env 的指令，也是 policy 得知目標的唯一來源。回合怎麼結束，用 `env.termination_manager.get_term(name)` 查 `success`、`pushed`、`wrong_tile`（Reach）、`dropped`（托盤、立牌、牌架）、`time_out`。

### 在瀏覽器預覽 task

[`docker/mahjong-newton-cpu`](../../../docker/mahjong-newton-cpu/Dockerfile) 的映像檔在 CPU 映像檔上裝好本專案，Isaac Lab 的 CLI 就能直接跑這些 task。先建好 CPU 映像檔，再在 `mahjong/` 下執行：

```bash
docker build -t mahjong-newton-cpu --build-context project=. ../docker/mahjong-newton-cpu
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD":/workspace:ro mahjong-newton-cpu isaaclab zero_agent --task Mahjong-Tray7TwosFaces-SO101-v1 --num_envs 1 --device cpu --viz viser presets=newton_mjwarp,newton_renderer
```

接著打開 http://localhost:8080，按 Ctrl+C 結束。安裝是 editable，執行時掛載的目錄會取代 `/workspace`，所以改程式碼不用重建映像檔；`pyproject.toml` 的 entry point 改了才要重建。第一次啟動要編譯 Warp 的 kernel，約 30 秒；加上 `-v isaaclab-cpu-cache:/root/.cache` 可以在每次執行之間保留。

映像檔裡的 `sitecustomize.py` 讓 Viser 照 stage 的方式打光，盡量接近 Isaac Sim：

- 關掉 Viser 自己的燈、環境貼圖和白色背景（Isaac Sim 只有 stage 上的燈，也沒有 dome light）。
- 把 stage 上每盞 `RectLight` 依尺寸、位置、色溫、亮度放成面光源。
- 修正 Newton 傳給 Viser 的顏色色彩空間（原本黑色墊子會顯示成灰色），牌面用白色牌面的 roughness 0.16。

Viser 是光柵化，所以用近似補上光柵化做不到的部分：

- 面光源不能投影，四分之一的亮度移到同位置、會投影的 spot light。
- 白色箱壁的反光（RTX 的 indirect diffuse）用 ambient 補光代替。
- 曝光和補光量是對著第一個評估回合 `front_cam` 的 RTX 畫面調的，箱底和牌的側面亮度差在 255 分之 5 以內，牌面暗約 20；墊子仍比 RTX 黑，因為它反射白色箱壁的光做不出來。

所以這裡適合看擺位和動作，也可以拿來展示，但不能拿來判斷 policy 看到的畫面：policy 看的是相機的 Newton renderer 影像。

視角一開始在燈箱裡、手臂的左側；用 `-e VISER_EYE=x,y,z -e VISER_LOOKAT=x,y,z` 移動，單位是公尺，座標是場景座標系，`-e VISER_FOV_DEG=` 改垂直視角。

### 工具

| 用途                       | 指令                                                                                                                                                                                | 環境          |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| 重建場景資產               | `uv run scripts/mahjong/build_scene.py`，再 `uv run scripts/mahjong/check_scene.py`                                                                                                 | uv（PEP 723） |
| 驗證支架不被手臂碰到       | `python -m mahjong_lab.tools.check_stand`，6 顆 CPU 約 17 分鐘；空隙小於 1 cm 時 exit 1；相機、墊子、手臂或規劃改了要重跑                                                           | Isaac Lab     |
| 驗證搆得到的半徑           | `python -m mahjong_lab.tools.check_reach`；墊子或手臂改了，加 `--write assets/scenes/mahjong/reach.json` 重量                                                                       | Isaac Lab     |
| 驗收                       | `python -m mahjong_lab.tools.smoke --envs 4`；PhysX 加 `--physics isaacsim_physx --device cuda:0`                                                                                   | Isaac Lab     |
| Reach scripted policy 驗收 | `python -m mahjong_lab.tools.run_scripted --envs 4 --episodes 2`；PhysX 同上加參數。錄製前用同樣的 `--faces`、`--start-offset-deg`、`--perturb` 不渲染試跑，看結束方式和 `clear mm` | Isaac Lab     |
| 效能                       | `isaaclab benchmark runtime --task Mahjong-Reach17-SO101-v1 --device cpu physics=newton_mjwarp`                                                                                     | Isaac Lab     |
| 錄製資料集                 | `python -m mahjong_lab.tools.record --num-tiles 7 --episodes 1000 --root dataset/mahjong_v1`，見[錄製](docs/recording_zh_hant.md)                                                   | Isaac Lab     |
| 驗證夾取搆得到的範圍       | `python -m mahjong_lab.tools.check_grasp`；墊子、托盤、手臂或抓法改了，加 `--write assets/scenes/mahjong/grasp.json` 重量，`--stride` 調格點                                        | Isaac Lab     |
| 托盤 task 驗收             | `python -m mahjong_lab.tools.run_tray --envs 4 --episodes 2`；Newton 上加 `--pick-only`，放牌的驗收要 PhysX（`--physics isaacsim_physx --device cuda:0`）                           | Isaac Lab     |
| 驗證立牌點                 | `python -m mahjong_lab.tools.check_stand_tile`；立牌點、墊子、手臂或立牌動作改了，加 `--write assets/scenes/mahjong/stand.json` 重量                                                | Isaac Lab     |
| 立牌 task 驗收             | `python -m mahjong_lab.tools.run_stand --envs 4 --episodes 2`；PhysX 同上加參數                                                                                                     | Isaac Lab     |
| 驗證牌架的夾法             | `python -m mahjong_lab.tools.check_rack`；牌架、立牌點、手臂或牌架的 policy 改了，加 `--write assets/scenes/mahjong/rack.json` 重量                                                 | Isaac Lab     |
| 牌架 task 驗收             | `python -m mahjong_lab.tools.run_rack --task rack --envs 4 --episodes 2`，StandRack 用 `--task stand_rack`；PhysX 同上加參數                                                        | Isaac Lab     |
| 評估 policy                | `python -m mahjong_lab.tools.serve --task tray --faces red --lerobot-eval <pretrained_model> --n-episodes 100`，見[在模擬中評估](../../README_zh_hant.md#在模擬中評估)              | Isaac Lab     |
| 驗證評估用的 env           | `python -m mahjong_lab.tools.replay_tray <record.py 錄的托盤 HDF5> --faces red`：在評估用的 env 重播錄下的回合，看它們能不能再成功一次                                              | Isaac Lab     |
| StandRack 評估依路線拆分   | `python -m mahjong_lab.tools.eval_routes outputs/eval/NAME --faces twos`，寫出 `routes.csv`                                                                                         | Isaac Lab     |
| 模擬 DAgger                | `python -m mahjong_lab.tools.dagger --faces twos --lerobot-eval <pretrained_model> ...`，托盤 task；參數見它的 docstring                                                            | Isaac Lab     |
| 擷取 front_cam 畫面        | `python -m mahjong_lab.tools.capture_faces --num-tiles 17 --out outputs/faces/front_cam.npz`，給 `src/analysis/face_probe.py` 用                                                    | Isaac Lab     |
| 預覽整副牌                 | 在 host 執行 `scripts/mahjong/view_tiles.sh`，再打開 http://localhost:8080；見[麻將牌資產](../../assets/objects/mahjong/README_zh_hant.md#docker-newton-cpu-預覽)                   |

### 測試

純邏輯的測試在 uv 環境跑，需要 Isaac Lab 的會自動跳過；那些在 Docker 裡跑。場景會引用手臂的產生檔，這些檔案沒有放進 repo，要先建一次，做法見 [assets/robots/so_follower](../../assets/robots/so_follower/README_zh_hant.md)；沒建的話，約 75 個測試會因為找不到 `webcam_mount_wrist.usdc` 而失敗。在 CPU 上約要 12 分鐘。

```bash
uv run assets/robots/so_follower/fetch_so_arm.py
uv run assets/robots/so_follower/build_so_follower.py
```

```bash
uv run pytest tests/test_mahjong_*.py
docker run --rm -v "$PWD":/work:ro -w /work --entrypoint bash isaaclab3-newton-cpu:v3.0.0 -c '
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
| Isaac Lab            | 維持 `v3.0.0`（`e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`）                                                                                 |
| 錄製                 | Isaac Lab 的 HDF5 轉成 LeRobot，Reach 每個 N 一個資料集，托盤、立牌與牌架 task 每個牌面組一個，見[錄製](docs/recording_zh_hant.md)          |
| 評估                 | `tools/serve.py` 經 WebSocket 交給 lerobot-eval                                                                                             |
| Domain randomization | 只有托盤 task 的場景移動（`tasks/tray/variation.py`）                                                                                       |
| Reward               | 不做                                                                                                                                        |

## 文件

| 文件                                               | 內容                                                                          |
| -------------------------------------------------- | ----------------------------------------------------------------------------- |
| [任務](tasks/README_zh_hant.md)                    | 各任務的定義、成功與失敗，以及場景的差異，以程式碼為準                        |
| [Reach task 與場景](docs/reach_zh_hant.md)         | reach 任務定義的補充說明、牌名；燈箱、相機取景、牌的接觸參數                  |
| [Scripted policy](docs/scripted_policy_zh_hant.md) | 產生示範的規劃方式、懸停擾動（DART），以及伺服在重力下的下垂與前饋補償        |
| [托盤 task](docs/tray_zh_hant.md)                  | 夾取與放牌、斜夾、修正示範（detour）、模擬裡的 DAgger、驗收結果與限制         |
| [立牌 task](docs/stand_zh_hant.md)                 | 立牌點、平放與重夾、翻起與放手、驗收結果與限制                                |
| [牌架 task](docs/rack_zh_hant.md)                  | 7 槽牌架與它的位置、放好的判定、從立牌點開始的子 task、scripted policy 的設計 |
| [錄製](docs/recording_zh_hant.md)                  | HDF5 到 LeRobot 的錄製流程、公開資料集、GPU 記憶體與磁碟的實測                |
| [程式架構與參數來源](docs/design_zh_hant.md)       | 設計原則、檔案結構、每個參數的出處、套用的 Isaac Lab 慣例、Python 環境        |
| [實作順序與驗收](docs/implementation_zh_hant.md)   | 53 個階段的實作與驗證、Newton 與 PhysX 上的驗收結果、待討論的事               |

用這個環境做的訓練與評估實驗，見 [experiments/mahjong](../../experiments/mahjong/README_zh_hant.md)。
