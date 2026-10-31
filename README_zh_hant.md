# mahjong

[English](README.md) | 繁體中文

SO-101 麻將專案：Isaac Lab 任務、scripted 示範、從示範錄成的 LeRobot 資料集、用這些資料訓練的 policy，以及實機測試。[最上層的 README](../README_zh_hant.md) 整理了結果；產生這些結果的東西都在這個資料夾裡。

## 流程

驗收 → 錄製 → 訓練 → 評估 → 實機。每一步的產出是下一步的輸入：

| 步驟                          | 做什麼                                             | 產出                                   | 在哪裡跑                              |
| ----------------------------- | -------------------------------------------------- | -------------------------------------- | ------------------------------------- |
| [物理驗收](#物理驗收)         | scripted policy 在將錄製的引擎上跑任務，通過才能錄 | `outputs/accept/<key>.json`            | 本機 Newton 檢查流程；vast.ai ovphysx |
| [資料蒐集](#資料蒐集)         | 錄成 HDF5，轉成 LeRobot 資料集                     | Hub 上的資料集                         | Mac（ovphysx）或 vast.ai              |
| [模型訓練](#模型訓練)         | 用資料集訓練 ACT、pi0.5 等                         | Hub 模型 repo 的 `step-<n>` checkpoint | 本機 CPU 或 MPS；vast.ai              |
| [在模擬中評估](#在模擬中評估) | `lerobot-eval` 在模擬裡跑 checkpoint               | `episodes.jsonl`，成功回合數           | 本機 Newton；vast.ai                  |
| [實機 rollout](#實機-rollout) | 在實體手臂上跑 checkpoint                          | 實機結果                               | 接著手臂的電腦                        |

## 安裝

需要的工具：

- uv。Python 3.12 由 `uv sync` 準備，`pyproject.toml` 限定 `>=3.12,<3.13`。
- Docker，用來建本機的 Newton CPU image。[`docker/Dockerfile`](docker/Dockerfile) 為 linux/arm64 且沒有 CUDA 的主機設計，例如 Apple Silicon 的 Mac；其他平台沒有驗證過。
- macOS，如果要在本機錄製：[資料蒐集](#資料蒐集)的本機做法用 macOS 版的 `ovphysx` 和以 Metal 渲染的 mirabilis。
- 不需要本機 GPU：GPU 的工作交給 vast.ai 的 job。

專案使用兩個 Python 環境，因為目前釘住的 LeRobot 和 Isaac Lab 要求不同版本的 `numpy`（見[為什麼要兩個環境](#為什麼要兩個環境)）：

| 環境                   | 用途                                                | 設定方式                                                     |
| ---------------------- | --------------------------------------------------- | ------------------------------------------------------------ |
| uv 專案（這個資料夾）  | LeRobot：訓練、`lerobot-eval`、資料集轉換、實體手臂 | `uv sync`                                                    |
| Isaac Lab，本機 CPU    | 在 Newton MuJoCo-Warp 上跑測試與流程檢查            | 下面的 Docker image                                          |
| Isaac Lab，vast.ai GPU | 在 PhysX 上錄製、驗收與評估                         | [cloud/vast](cloud/vast/README_zh_hant.md#設定) 的一次性設定 |

在這個資料夾下：

```sh
uv sync
uv run assets/robots/so_follower/fetch_so_arm.py        # 手臂的上游檔案，不進版控
uv run assets/robots/so_follower/build_so_follower.py   # 場景需要的手臂產生檔
uv run pytest
```

本機的 Isaac Lab 環境是用 `docker/Dockerfile` 建的單一 CPU image，裝好本專案：

```sh
docker build -t mahjong-newton-cpu -f docker/Dockerfile .
docker run --rm -v "$PWD":/workspace:ro mahjong-newton-cpu isaaclab list_envs
```

這個 image 含 CPU 上的 Isaac Lab（做法同 [`docker/isaaclab-newton-cpu`](../docker/isaaclab-newton-cpu/README_zh_hant.md)，複製過來讓這個目錄能獨立建置）和這個專案的套件，`isaaclab` 才找得到任務。掛載的原始碼變更會直接生效；套件中繼資料、依賴和 image 內容變更則需要重建。vast.ai 的 job 不需要安裝：它們把 `src/` 加進 Python 路徑。在其他 Isaac Lab 環境裡，只安裝 `mahjong_lab` 套件：`uv pip install --python <isaaclab python> --no-deps -e .`。

### 為什麼要兩個環境

LeRobot 和 Isaac Lab 不能裝在同一個 Python 環境：LeRobot 把 `numpy` 限制在 Isaac Lab 所附版本以下。

| 套件    | 目前釘住的 LeRobot 的要求 | Isaac Lab 的 uv 專案（`v3.0.0`） |
| ------- | ------------------------- | -------------------------------- |
| `numpy` | `>=2.0.0,<2.3.0`          | 2.5.1                            |

2026-10-31 檢查：版本是 `v3.0.0` CPU 映像檔實際 import 到的，要求上限在釘住的 commit 和 LeRobot 的 `main` 上的 `pyproject.toml` 相同。

所以專案維持兩個環境，彼此不互相 import：Isaac Lab 的環境跑 task、scripted policy 與錄製，這個 uv 專案負責轉換 LeRobot 資料集與訓練。兩邊透過檔案交換資料（錄下的回合存成 HDF5）；評估時，task 在 Isaac Lab 的環境裡當成 server，這個專案的 `lerobot-eval` 透過 `src/mahjong_lab/remote/` 驅動它，tensor 以 safetensors 格式經 WebSocket 傳輸。

## 任務

SO-101 依指令在 light box 裡操作麻將牌。共有五個任務，每個任務都有一張牌（紅中，`1RedFaces`）和七張牌（二的牌面，`7TwosFaces`）兩個版本，七張牌的版本由指令指名要處理哪一張。

七張牌是三種數牌各取「二」，加上東風和三元牌；一張牌是紅中：

| 二萬                                                                               | 二筒                                                                         | 二索                                                                           | 東風                                                                            | 紅中                                                                             | 青發                                                                               | 白板                                                                               |
| ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| <img src="assets/objects/mahjong/textures/characters_2.png" alt="二萬" width="56"> | <img src="assets/objects/mahjong/textures/dots_2.png" alt="二筒" width="56"> | <img src="assets/objects/mahjong/textures/bamboo_2.png" alt="二索" width="56"> | <img src="assets/objects/mahjong/textures/wind_east.png" alt="東風" width="56"> | <img src="assets/objects/mahjong/textures/dragon_red.png" alt="紅中" width="56"> | <img src="assets/objects/mahjong/textures/dragon_green.png" alt="青發" width="56"> | <img src="assets/objects/mahjong/textures/dragon_white.png" alt="白板" width="56"> |

| 任務      | 手臂做什麼                   | 指令                                                |
| --------- | ---------------------------- | --------------------------------------------------- |
| Reach     | 停在指名的牌上方             | `Point at the {name} tile.`                         |
| Tray      | 夾起指名的牌，放進托盤       | `Pick up the {name} tile and place it in the tray.` |
| Stand     | 夾起指名的牌，把它立起來     | `Stand the {name} tile up.`                         |
| Rack      | 把已經立在立牌點的牌放進牌架 | `Put the {name} tile in the rack.`                  |
| StandRack | 把指名的牌立起來，再放進牌架 | `Put the {name} tile in the rack.`                  |

已發布的 scripted 示範在 Hub 的集合 [Mahjong v1 sim demonstrations](https://huggingface.co/collections/tc-huang-mahjong/mahjong-v1-sim-demonstrations)；用它們訓練的模型見 [experiments/mahjong](experiments/mahjong/README_zh_hant.md#各-task-的資料集與模型)。各任務的定義、成功與失敗見 [tasks](src/mahjong_lab/tasks/README_zh_hant.md)。

| Task ID                                | 牌數 | 示範資料                                                                                                                       | 第 0 回合：左 `front_cam`，右 `gripper_cam`                                                              |
| -------------------------------------- | ---- | ------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------- |
| `Mahjong-Reach1RedFaces-SO101-v1`      | 1    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_reach01_ovphysx_perturb_off5_mirabilis-mac)               | <img src="assets/media/mahjong_v1_reach01_red.webp" alt="Reach，1 張牌：Red Dragon" width="320">         |
| `Mahjong-Reach7TwosFaces-SO101-v1`     | 7    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_reach07_twos_ovphysx_perturb_off5_mirabilis-mac)          | <img src="assets/media/mahjong_v1_reach07_twos.webp" alt="Reach，7 張牌：East Wind" width="320">         |
| `Mahjong-Tray1RedFaces-SO101-v1`       | 1    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_tray01_red_ovphysx_detour_vary_off5_mirabilis-mac)        | <img src="assets/media/mahjong_v1_tray01_red.webp" alt="Tray，1 張牌：Red Dragon" width="320">           |
| `Mahjong-Tray7TwosFaces-SO101-v1`      | 7    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_mirabilis-mac)       | <img src="assets/media/mahjong_v1_tray07_twos.webp" alt="Tray，7 張牌：White Dragon" width="320">        |
| `Mahjong-Stand1RedFaces-SO101-v1`      | 1    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand01_red_ovphysx_detour_vary_off5_mirabilis-mac)       | <img src="assets/media/mahjong_v1_stand01_red.webp" alt="Stand，1 張牌：Red Dragon" width="320">         |
| `Mahjong-Stand7TwosFaces-SO101-v1`     | 7    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand07_twos_ovphysx_detour_vary_off5_mirabilis-mac)      | <img src="assets/media/mahjong_v1_stand07_twos.webp" alt="Stand，7 張牌：East Wind" width="320">         |
| `Mahjong-Rack1RedFaces-SO101-v1`       | 1    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_rack01_red_ovphysx_detour_vary_off5_mirabilis-mac)        | <img src="assets/media/mahjong_v1_rack01_red.webp" alt="Rack，1 張牌：Red Dragon" width="320">           |
| `Mahjong-Rack7TwosFaces-SO101-v1`      | 7    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_rack07_twos_ovphysx_detour_vary_off5_mirabilis-mac)       | <img src="assets/media/mahjong_v1_rack07_twos.webp" alt="Rack，7 張牌：East Wind" width="320">           |
| `Mahjong-StandRack1RedFaces-SO101-v1`  | 1    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand_rack01_red_ovphysx_detour_vary_off5_mirabilis-mac)  | <img src="assets/media/mahjong_v1_standrack01_red.webp" alt="StandRack，1 張牌：Red Dragon" width="320"> |
| `Mahjong-StandRack7TwosFaces-SO101-v1` | 7    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand_rack07_twos_ovphysx_detour_vary_off5_mirabilis-mac) | <img src="assets/media/mahjong_v1_standrack07_twos.webp" alt="StandRack，7 張牌：East Wind" width="320"> |

## 相機校正

影像是用真實相機校正出來的鏡頭渲染的，所以 policy 看到的視角和真實相機一致。每台相機在 640 × 480 下用棋盤格校正一次，結果已放進 repo：[`experiments/mahjong/results/camera_calib`](experiments/mahjong/results/camera_calib)。

| 相機          | 真實相機              | 校正結果        | 模擬鏡頭                            |
| ------------- | --------------------- | --------------- | ----------------------------------- |
| `front_cam`   | Logitech C920         | 垂直視角 42.36° | `assets/scenes/mahjong/layout.json` |
| `gripper_cam` | Vinmooog 1080p webcam | 水平視角 41.25° | 焦距 3.6 mm、光圈寬度 2.71 mm       |

模擬鏡頭是針孔模型：真實鏡頭的畸變和偏離中心的主點沒有建模，實機 rollout 改在另一端處理：用同一份內參把每一幀真實畫面重新映射到模擬鏡頭（見[實機 rollout](#實機-rollout)）。

```sh
uv run scripts/real/calibrate_camera.py outputs/camera_calib/front_cam \
  --camera 0 --square-mm 20.0
```

棋盤格用 A4、11 × 8 格、每格 20 mm 的版本（[`calib.io_CHECKERBOARD_297x210_8x11_20.pdf`](experiments/mahjong/results/camera_calib/calib.io_CHECKERBOARD_297x210_8x11_20.pdf)），以 100 % 比例印出並貼在平面上；實機[前置準備](#前置準備)的場景和相機步驟用的是同一塊。拍 20 到 30 張，按 `q` 校正並在旁邊寫出 `intrinsics.json`。完整步驟見 [scripts/real](scripts/real/README_zh_hant.md)。只有換相機或鏡頭才需要重新校正：模擬直接讀已提交的數值。

| 存下的畫面                                                                                                                                  | 同一張，偵測到的角點                                                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| <img src="experiments/mahjong/results/camera_calib/gripper_cam/019.png" alt="夾爪 webcam 看到的棋盤格，是校正時存下的畫面之一" width="320"> | <img src="assets/media/mahjong_calibration_corners.webp" alt="同一張畫面，畫出偵測到的 70 個內角點" width="320"> |

`calibrate_camera.py` 會在每張畫面存下之前畫出偵測到的角點。左邊是存下的畫面（`gripper_cam/019.png`），右邊是用工具自己的 OpenCV 呼叫在同一張上重新偵測並畫出的角點；存下的 66 張裡有 65 張偵測得到。

<details>
<summary>相關檔案</summary>

| 檔案                                        | 角色                         |
| ------------------------------------------- | ---------------------------- |
| `scripts/real/calibrate_camera.py`          | 用棋盤格影像算 webcam 的內參 |
| `assets/scenes/mahjong/layout.json`         | 模擬鏡頭和相機的擺放         |
| `experiments/mahjong/results/camera_calib/` | 兩台相機校正出的內參         |

</details>

## 在 vast.ai 上跑 job

驗收、錄製、訓練和評估都有 vast.ai 的 job，用同一個 `vast.py` 啟動；各 job 自己的環境變數放在各節的 vast.ai 小節。

### 設定

需要兩個 token；`vast.py` 依序從 shell、repository 根目錄的 `.env` 取值（SSH 金鑰等其他設定見 [cloud/vast](cloud/vast/README_zh_hant.md#設定)）：

- vast.ai 的 API key：放在 `~/.config/vastai/vast_api_key`，`vastai set api-key` 會寫在這裡。
- `HF_TOKEN`：讀寫 Hub 上的資料集、驗收紀錄與模型；PI0 和 PI0.5 的帳號還要已同意 `google/paligemma-3b-pt-224` 的授權。

### 主機的環境

主機在租到之後才準備，沒有預先建好的 image：

1. 容器跑 `vast.py` 的公開基本 image `vastai/base-image:cuda-12.8.1-auto`，並設 `NVIDIA_DRIVER_CAPABILITIES=all`，讓主機提供 RTX 渲染要用的圖形函式庫。
2. 上傳 `--commit` 那一版的程式，所以啟動前要先 commit。
3. `cloud/jobs/setup_lab.sh` 補上 Kit 需要的系統函式庫，確認 NVIDIA driver 不舊於 `MIN_DRIVER`（580.95.05），裝 uv 和手臂的 mesh，再把 Isaac Lab 裝在 `ISAACLAB_REF` 那個 commit。`PHYSICS=ovphysx` 不跑 Kit，所以不裝 Isaac Sim。

`vast.py` 在租之前就依 `MIN_DRIVER` 過濾主機；setup 在主機上再確認一次。主機要有 RT core 的 GPU（A40、L40、RTX 4090、RTX 5090、RTX PRO 系列；A100、H100 不行）。預設租資料中心、verified 的主機；`--community` 放寬這些條件，價格約一半，但主機方看得到機器上的東西，所以不放任何 secret，用 `cloud/vast/community.sh` 啟動（見[在模擬中評估](#在模擬中評估)）。

### 啟動

```sh
uv run python cloud/vast/vast.py --state <name> launch --commit <sha> \
  --task cloud/jobs/<job>.yaml --env KEY=VALUE --yes
```

| 部分              | 意思                                                                                   | 可以換成                                                                                                         |
| ----------------- | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `--state <name>`  | 這次租用的紀錄，存在 `outputs/vast/<name>.json`；每個 job 各用一個名字，才不會互相覆蓋 | 任意名稱；慣例是驗收 `accept`、錄製 `rec`、訓練 `train`                                                          |
| `launch`          | 租主機、上傳程式並開始跑                                                               | `finish --repo <owner>/<model>`（訓練用，見[模型訓練](#模型訓練)）、`status`、`logs`、`offers`                   |
| `--commit <sha>`  | 主機跑的程式版本                                                                       | 任何已 commit 的版本                                                                                             |
| `--task`          | 要跑的 job                                                                             | `cloud/jobs/` 下的 `accept.yaml`、`record.yaml`、`train_act.yaml`、`train_pi05.yaml`、`eval.yaml`、`dagger.yaml` |
| `--env KEY=VALUE` | 傳給 job 的環境變數，可重複                                                            | 各 job 的變數見各節的表                                                                                          |
| `--yes`           | 真的租主機                                                                             | 不加只預覽（dry run），把要上傳的腳本寫到 `outputs/vast/preview_*`                                               |

`--max-hours`（預設 2.5）一到，看門狗會暫停機器，避免忘了關而持續計費；其他旗標（`--gpus`、`--max-dph` 等）見 `vast.py launch --help`。

## 物理驗收

任務的 scripted policy 在錄任何資料之前，要先在將錄製的引擎上通過驗收：讓它在多個環境裡跑任務，同時滿足兩個條件才算通過：

- 成功的回合數至少是全部減 3（`ACCEPT_MIN` 的預設）；
- 沒有推動任何一張牌。

Reach 的工具不印統計，以結束碼 0 為通過。

|      | 本機                              | 在 vast.ai 上                                    |
| ---- | --------------------------------- | ------------------------------------------------ |
| 引擎 | Newton MuJoCo-Warp（CPU 上）      | `ovphysx`（或 `isaacsim_physx`），即將錄製的引擎 |
| 用途 | 只檢查程式和流程，不代表資料      | 正式驗收，通過了錄製 job 才肯錄                  |
| 規模 | 自訂，例如 2 個環境 × 2 個回合    | 預設 16 個環境 × 8 個回合                        |
| 結果 | 印在終端機，有回合失敗就以 1 結束 | `outputs/accept/<key>.json`，並上傳到 Hub        |

### Policy 選項

驗收的是一組 policy 選項。本機直接給 `run_*` 工具，在 vast.ai 上放進 `RECORD_ARGS`；`RECORD_ARGS` 和錄製 job 的寫法相同（用 `--task` 指定任務），所以驗收和錄製用的是同一組。各任務有哪些選項：

| 任務            | 本機的工具                         | `--perturb` | `--detour` | `--vary` | 起始靜止                    |
| --------------- | ---------------------------------- | ----------- | ---------- | -------- | --------------------------- |
| Reach           | `run_reach`                        | 有          | 無         | 無       | 無                          |
| 托盤            | `run_tray`                         | 有          | 有         | 有       | 有（`--start-still-steps`） |
| 立牌            | `run_stand`                        | 無          | 有         | 有       | 有（`--start-still-steps`） |
| 牌架、StandRack | `run_rack --task rack\|stand_rack` | 無          | 有         | 有       | 有（`--start-still`）       |

腳本沒有的選項加了會報錯。每個任務都有 `--faces` 和 `--start-offset-deg`：

| 選項                 | 意思                         | 可以是                        |
| -------------------- | ---------------------------- | ----------------------------- |
| `--faces`            | 牌面集合                     | `twos`（七張）、`red`（一張） |
| `--start-offset-deg` | 手臂起始姿勢的偏移（度）     | 預設 0                        |
| `--perturb`          | 把手臂從懸停點推開再回來     | 不加就不推                    |
| `--detour`           | 有時偏離懸停點接近，再穿過它 | 不加就是直接接近              |
| `--vary`             | 每次夾取抽樣夾法、懸停和速度 | 不加就是固定值                |

`run_reach` 還要用 `--num-tiles` 給牌數：`twos` 是 7，`red` 是 1。

### 本機

[`docker/Dockerfile`](docker/Dockerfile) 的 CPU image（建法見[安裝](#安裝)）用 Newton MuJoCo-Warp 在 CPU 上執行 policy。Newton 的接觸和實際錄製的引擎不同；托盤任務在 Newton 上只判斷夾取，原因見[任務](src/mahjong_lab/tasks/README_zh_hant.md#托盤)。

```sh
docker run --rm -v "$PWD":/workspace:ro mahjong-newton-cpu \
  python -m mahjong_lab.scripts.run_tray --faces twos --envs 2 --episodes 2 \
  --start-offset-deg 5 --detour --vary --physics newton_mjwarp
```

| 部分                   | 意思                                                   | 可以換成                                                               |
| ---------------------- | ------------------------------------------------------ | ---------------------------------------------------------------------- |
| `run_tray`             | 要驗收的任務                                           | 上表的其他工具                                                         |
| `--envs`、`--episodes` | 平行的環境數，以及每個環境跑幾個回合（相乘是總回合數） | 任意正整數                                                             |
| `--physics`            | 物理引擎                                               | `newton_mjwarp`（預設，CPU image 用這個）、`isaacsim_physx`、`ovphysx` |

### 在 vast.ai 上

accept job 在租來的 GPU 上跑同一個工具。啟動方式和 token 見[在 vast.ai 上跑 job](#在-vastai-上跑-job)。

```sh
uv run python cloud/vast/vast.py --state accept launch --commit <sha> \
  --task cloud/jobs/accept.yaml --env ACCEPT_EULA=Y --env PHYSICS=ovphysx \
  --env RECORD_ARGS="--task tray --faces twos --detour --vary --start-offset-deg 5" \
  --env HUB_DATASET=tc-huang-mahjong --yes
```

| 變數                               | 意思                                                                                                         | 可以是                                                                                                                                                               |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ACCEPT_EULA=Y`                    | 同意 NVIDIA Isaac Sim 的授權條款                                                                             | 只能是 `Y`                                                                                                                                                           |
| `PHYSICS=ovphysx`                  | 驗收用的引擎，要和之後錄製用的相同                                                                           | `ovphysx`、`isaacsim_physx`                                                                                                                                          |
| `RECORD_ARGS`                      | 要驗收的 policy，即上面的 policy 選項                                                                        | Reach：`--faces <red\|twos> --perturb --start-offset-deg 5`；其他：`--task <tray\|stand\|rack\|stand_rack> --faces <red\|twos> --detour --vary --start-offset-deg 5` |
| `HUB_DATASET=tc-huang-mahjong`     | 驗收紀錄上傳到哪個 Hub 帳號；launcher 會補成 `<帳號>/<資料集名>`，資料集名由 `RECORD_ARGS` 和 `PHYSICS` 決定 | 你的 Hub 帳號或組織                                                                                                                                                  |
| `ENVS`、`EPISODES`（沒寫在指令裡） | 環境數，以及每個環境跑幾個回合                                                                               | 預設 16 和 8                                                                                                                                                         |

job 會寫出 `outputs/accept/<key>.json`，記錄 policy、引擎、程式的 commit、GPU 以及回合怎麼結束，並把同一份檔案上傳到 Hub 資料集的 `acceptance/`。錄製 job 依 `RECORD_ARGS`、引擎和程式找這份紀錄，找不到就拒絕錄製，除非設定 `SKIP_ACCEPTANCE=1`。

<details>
<summary>相關檔案</summary>

| 檔案                                             | 角色                                                                           |
| ------------------------------------------------ | ------------------------------------------------------------------------------ |
| `cloud/jobs/accept.py`、`accept.yaml`            | 以 vast.ai job 執行的驗收，和它的紀錄                                          |
| `src/mahjong_lab/scripts/run_*.py`、`smoke.py`   | 各任務的 scripted policy，以及靜止手臂的漂移和約束檢查                         |
| `src/mahjong_lab/scripts/check_*.py`             | reach、夾取、立牌、牌架和相機架的幾何檢查，寫入 `assets/scenes/mahjong/*.json` |
| `src/mahjong_lab/docs/implementation_zh_hant.md` | 每次驗收的執行，附引擎、日期和費用                                             |

</details>

## 資料蒐集

scripted policy 把示範錄成一批批 HDF5；uv 環境會在下一批錄製的同時，把上一批轉成 LeRobot 資料集。各選項、公開的資料集和錄製的成本見[錄製](src/mahjong_lab/docs/recording_zh_hant.md)。

`record` 的選項，在本機直接給，在 vast.ai 上放進 `RECORD_ARGS`。`--faces`、`--detour`、`--vary`、`--start-offset-deg`、`--perturb`、`--start-still` 的意思和[物理驗收的 policy 選項](#policy-選項)相同，各任務有哪些見那裡的表。

| 選項            | 意思                                                                     | 可以是                                                                 |
| --------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------- |
| `--task`        | 錄哪個任務                                                               | `reach`（預設，要加 `--faces`）、`tray`、`stand`、`rack`、`stand_rack` |
| `--episodes`    | 要錄到幾個成功的回合（必填）                                             | 任意正整數                                                             |
| `--chunk`       | 每一批（chunk）幾個成功的回合；一批寫成一個 HDF5，轉換和上傳都以批為單位 | 預設 100                                                               |
| `--envs`        | 同時模擬的環境數                                                         | 預設 4                                                                 |
| `--skip-frames` | 轉成 LeRobot 時，每個回合開頭丟掉的幀數                                  | 預設 0；`--start-still` 需要它                                         |
| `--root`        | 放 LeRobot 資料集的目錄；沒給就只寫 HDF5、不轉換                         | 任意目錄                                                               |

### 本機

在 Mac 上，ovphysx 用 CPU 模擬，[mirabilis](https://github.com/tc-huang/mirabilis) 以 Metal 光線追蹤渲染相機；Hub 集合裡的資料集就是這樣錄的，在 M5 Max 上托盤任務每小時約 900 個回合。在 `mahjong/` 下，用裝了 macOS 版 `ovphysx` 的 Isaac Lab 的 Python，並把 mirabilis 的 `mirabilis` 和 `isaaclab_mirabilis` 套件放進 `PYTHONPATH`：

```sh
PYTHONPATH=src:<mirabilis packages> <isaaclab python> -m mahjong_lab.scripts.record \
  --physics ovphysx --renderer mirabilis --mirabilis-quality mac \
  --vcodec h264_videotoolbox --task tray --faces twos --detour --vary \
  --start-offset-deg 5 --skip-frames 10 --workers 2 --envs 8 --chunk 16 \
  --episodes 1000 --root dataset
```

只有本機才有的部分：

| 部分                                  | 意思                                                    | 可以換成                                     |
| ------------------------------------- | ------------------------------------------------------- | -------------------------------------------- |
| `PYTHONPATH=src:<mirabilis packages>` | 讓 Python 找到 `mahjong_lab` 和 mirabilis 的兩個套件    | 固定這樣                                     |
| `<isaaclab python>`                   | 裝了 macOS 版 `ovphysx` 的 Isaac Lab 的 Python          | 你的路徑                                     |
| `--physics ovphysx`                   | 物理引擎（必填，沒有預設）                              | `newton_mjwarp`、`isaacsim_physx`、`ovphysx` |
| `--renderer mirabilis`                | 相機的渲染器                                            | `engine`（預設，用引擎自己的）、`mirabilis`  |
| `--mirabilis-quality mac`             | mirabilis 的畫質                                        | `newton`（預設）、`high`、`mac`              |
| `--vcodec h264_videotoolbox`          | 影片的編碼器                                            | 不給就用 LeRobot 預設的 `libsvtav1`          |
| `--workers 2`                         | 同時錄批次的行程數，各有 `--envs` 個環境；需要 `--root` | 預設 1                                       |

`src/data/push_to_hub.py` 會把資料集上傳到 Hugging Face Hub。

### 在 vast.ai 上

record job 只錄 accept job 以相同的 `RECORD_ARGS`、引擎和程式驗收通過的 policy（見[物理驗收](#物理驗收)），錄的同時檢查資料集並推到 Hub，當機後會接著錄：

```sh
uv run python cloud/vast/vast.py --state rec launch --commit <sha> \
  --task cloud/jobs/record.yaml --env ACCEPT_EULA=Y --env PHYSICS=ovphysx \
  --env RECORD_ARGS="--task tray --faces twos --detour --vary --start-offset-deg 5 \
    --episodes 1000 --chunk 25 --envs 16 --skip-frames 10 --root dataset" \
  --env HUB_DATASET=tc-huang-mahjong --yes
```

record job 的環境變數；`vast.py` 的部分見[在 vast.ai 上跑 job](#在-vastai-上跑-job)：

| 變數                           | 意思                                                                                                           | 可以是                      |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------- | --------------------------- |
| `ACCEPT_EULA=Y`                | 同意 NVIDIA Isaac Sim 的授權條款                                                                               | 只能是 `Y`                  |
| `PHYSICS=ovphysx`              | 錄製用的引擎，即本機的 `--physics`；要和驗收的相同                                                             | `ovphysx`、`isaacsim_physx` |
| `RECORD_ARGS`                  | 上表的 `record` 選項；影響 policy 的（`--task`、`--faces`、`--detour` 等）要和驗收時給的一致，才找得到驗收紀錄 | 見上表                      |
| `HUB_DATASET=tc-huang-mahjong` | 資料集推到哪個 Hub 帳號；資料集名同樣由 `RECORD_ARGS` 和 `PHYSICS` 決定                                        | 你的 Hub 帳號或組織         |

<details>
<summary>相關檔案</summary>

| 檔案                                                                            | 用途                                                                                                                          |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `src/mahjong_lab/tasks/`                                                        | reach、托盤、立牌與牌架任務：擺牌、觀測、成功與失敗                                                                           |
| `src/mahjong_lab/scripted/`                                                     | 示範這些任務的 scripted policy（`*_policy.py`）、把它們接上 env 的 expert（`*_bridge.py`），以及懸停擾動（`perturbation.py`） |
| `src/mahjong_lab/scripts/record.py`                                             | 把回合分批錄成 HDF5，並啟動轉換                                                                                               |
| `src/mahjong_lab/recorder.py`                                                   | 一個回合的 HDF5 裡有什麼                                                                                                      |
| `src/data/isaaclab_to_lerobot.py`                                               | 在 uv 環境把 HDF5 轉成 LeRobot 資料集                                                                                         |
| `src/data/export_scene.py`、`src/mahjong_lab/scripts/rerender.py`               | 從資料集的 `scene.*` 欄位重新渲染回合，可以換任一個引擎的 renderer                                                            |
| `src/data/check_dataset.py`                                                     | 上傳前檢查資料集的回合數、影片長度與抽樣畫面                                                                                  |
| `src/data/push_to_hub.py`                                                       | 把資料集上傳到 Hugging Face Hub                                                                                               |
| `src/mahjong_lab/scripts/dagger.py`、`src/mahjong_lab/scripted/intervention.py` | 托盤任務的模擬 DAgger：由 scripted policy 接手訓練出來的 policy，並錄下接手的過程                                             |
| `cloud/jobs/accept.yaml`、`record.yaml`、`dagger.yaml`                          | 驗收、錄製（含檢查與上傳）與 DAgger，任何平台都能跑的 job                                                                     |
| `cloud/vast/community.sh`                                                       | 在 vast.ai 的 community 主機上跑 job                                                                                          |

</details>

## 模型訓練

policy 在 uv 環境裡用 LeRobot 訓練：ACT、PI0、PI0.5、SmolVLA 和 Multi-Task DiT 透過 `scripts/train_lerobot.sh`。每次訓練的設定、費用與結果記在 [experiments/mahjong](experiments/mahjong/README_zh_hant.md)。

兩邊的參數對照：

| 參數         | 本機                                                                             | 在 vast.ai 上                                                                                             |
| ------------ | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| 資料集       | `DATASET_ROOT=dataset/<dataset>`：本機的 LeRobot 資料集目錄                      | `DATASET_REPO=<owner>/<dataset>`：從 Hub 下載                                                             |
| policy       | 指令最後的名稱：`act`、`pi0`、`pi05`、`smolvla`、`multi_task_dit`                | `--task` 的 yaml：`train_act.yaml`、`train_pi05.yaml`                                                     |
| 精度         | `AMP=bf16`：用 LeRobot 原生的 bf16 autocast 和 fused AdamW；不給就用 policy 預設 | 同左                                                                                                      |
| 輸出         | `OUTPUT_DIR`：預設 `outputs/lerobot/<JOB_NAME>`，不能已經存在                    | `HUB_REPO=<owner>/<model>`：每個 checkpoint 推到 `step-<n>` 分支；名稱要是 `<policy>_<資料集名>[_<變體>]` |
| 其他訓練參數 | 接在 policy 名稱後面，會蓋過預設                                                 | `TRAIN_ARGS`                                                                                              |

### 本機

用本機的資料集，在 CPU 或 Mac 的 MPS 上訓練。PI0 和 PI0.5 需要已同意 `google/paligemma-3b-pt-224` 授權的帳號的 `HF_TOKEN`。

```sh
DATASET_ROOT=dataset/<dataset> scripts/train_lerobot.sh act
```

### 在 vast.ai 上

訓練 job 從 Hub 下載資料集，每個 checkpoint 推到模型 repo 的 `step-<n>` 分支；`finish` 會等最後一個 checkpoint、檢查上傳並銷毀主機。`train_act.yaml` 用同樣方式訓練 ACT。

```sh
uv run python cloud/vast/vast.py --state train launch --commit <sha> \
  --task cloud/jobs/train_pi05.yaml --env DATASET_REPO=<owner>/<dataset> \
  --env AMP=bf16 --env HUB_REPO=<owner>/<model> --yes
uv run python cloud/vast/vast.py --state train finish --repo <owner>/<model>
```

<details>
<summary>相關檔案</summary>

| 檔案                                                      | 用途                                                                            |
| --------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `scripts/train_lerobot.sh`                                | 帶本專案預設參數的 lerobot-train，用於 ACT、PI0、PI0.5、SmolVLA、Multi-Task DiT |
| `scripts/lerobot_train_mahjong.py`                        | 分切相機 checkpoint 與 MPS 訓練處理；bf16 使用 LeRobot 原生參數                 |
| `src/models/split_camera.py`                              | 把 `front_cam` 切成兩塊給 pi0.5 看的 preprocessor step                          |
| `src/data/global_quantiles.py`、`src/data/hover_dwell.py` | 用資料集的所有幀算 quantile 統計；擾動示範中懸停等待的訓練錨點                  |
| `cloud/vast/vast.py`、`cloud/jobs/train_*.yaml`           | vast.ai 上的訓練 task                                                           |

</details>

## 在模擬中評估

`mahjong_lab.scripts.serve` 在 Isaac Lab 的環境裡執行任務，uv 環境的 `lerobot-eval` 透過 WebSocket 連過來評估；它把每個回合的結果寫進 `outputs/eval/<task>_<時間>/episodes.jsonl`，或 `--eval-output-dir`。評估的 seed 從 1,000,000 起，和錄製的分開；預設的 `--stratify` 讓每種牌面當目標的次數相同。任務照 LeRobot 的模擬器慣例提供（[`lerobot_sim.py`](src/mahjong_lab/lerobot_sim.py)），plugin 會拒絕描述其他慣例的 server。其他選項見 [`serve.py`](src/mahjong_lab/scripts/serve.py) 的 docstring。

兩邊的參數對照；本機是 `serve` 加 `lerobot-eval` 的選項，vast.ai 是 eval job 的環境變數：

| 參數                       | 本機                                                                                              | 在 vast.ai 上                                                                                 |
| -------------------------- | ------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| 任務                       | `serve --task`                                                                                    | `TASK`（預設 `tray`）                                                                         |
| 牌面                       | `serve --faces`                                                                                   | `FACES`（預設 `twos`）                                                                        |
| 環境數                     | `serve --num-envs`，和 `lerobot-eval --eval.batch_size` 要相同                                    | `ENVS`（預設 14）                                                                             |
| 回合數                     | `lerobot-eval --eval.n_episodes`                                                                  | `EPISODES`（預設 84）                                                                         |
| 模型                       | `lerobot-eval --policy.path=<pretrained_model>`                                                   | `REPO=<owner>/<model>` 加 `REV=step-030000`；`REPO` 可列多個 `REPO@REV`，用逗號分開，依序評估 |
| 每個 action chunk 執行幾步 | `lerobot-eval --policy.n_action_steps`                                                            | `N_ACTION_STEPS`（預設 10）；可列多個，用逗號分開，依序評估                                   |
| 引擎                       | `serve --physics`                                                                                 | `PHYSICS`（預設 `isaacsim_physx`）                                                            |
| 起始偏移                   | `serve --start-offset-deg`（預設 0）                                                              | 固定 5 度                                                                                     |
| 其他 `serve` 選項          | 直接加在 `serve` 後面，例如 `--settle-steps 10`：reset 後先讓手臂停住 10 步，避開上一回合牌的殘影 | `SERVE_ARGS="--settle-steps 10"`                                                              |
| 結果的位置                 | `serve --eval-output-dir` 和 `lerobot-eval --output_dir`                                          | `NAME`：寫到 `outputs/eval/<NAME>`                                                            |

### 本機

[CPU 映像檔](src/mahjong_lab/README_zh_hant.md#在瀏覽器預覽-task)在 Newton MuJoCo-Warp 上提供任務，給 uv 環境裡的 policy 評估；不加 `--lerobot-eval` 時，`serve.py` 會等待 host 上啟動的 `lerobot-eval`。Newton 的物理和 renderer 與資料集錄製時不同，所以這只檢查 policy 的流程，不代表成功率；兩個環境每步約 0.8 秒。`--viz viser` 可以即時看評估（見[即時看評估](#即時看評估)）。

```sh
docker run --rm -p 127.0.0.1:8765:8765 -p 127.0.0.1:8080:8080 -v "$PWD":/workspace:ro \
  -v "$PWD/outputs":/workspace/outputs mahjong-newton-cpu \
  python -m mahjong_lab.scripts.serve --task tray --faces twos --num-envs 2 \
  --physics newton_mjwarp --device cpu --host 0.0.0.0 --viz viser \
  --eval-output-dir /workspace/outputs/eval/<run>
# 在 host 的另一個終端機
PYTHONPATH=src uv run lerobot-eval --policy.path=<pretrained_model> --policy.device=mps \
  --env.discover_packages_path=mahjong_lab.lerobot_plugin --env.type=mahjong \
  --eval.batch_size=2 --eval.n_episodes=2 --output_dir=outputs/eval/<run>_policy
```

只有本機才有的部分：

| 部分                                                                            | 意思                                                    | 可以換成                |
| ------------------------------------------------------------------------------- | ------------------------------------------------------- | ----------------------- |
| `-p 127.0.0.1:8765:8765`                                                        | 把 `serve` 的 WebSocket 埠開給 host 上的 `lerobot-eval` | 固定這樣                |
| `-p 127.0.0.1:8080:8080`                                                        | Viser 的網頁埠                                          | 不用 `--viz` 時可以拿掉 |
| `-v "$PWD":/workspace:ro`、`-v "$PWD/outputs":/workspace/outputs`               | 程式唯讀掛進去，結果寫回 host 的 `outputs/`             | 固定這樣                |
| `--physics newton_mjwarp --device cpu`                                          | CPU image 的引擎和裝置                                  | 固定這樣                |
| `--host 0.0.0.0`                                                                | 讓 container 外的 `lerobot-eval` 連得到                 | 預設 `127.0.0.1`        |
| `--viz viser`                                                                   | 在 `http://localhost:8080` 看 3D 畫面                   | 不加就沒有畫面          |
| `--env.discover_packages_path=mahjong_lab.lerobot_plugin`、`--env.type=mahjong` | 讓 `lerobot-eval` 載入並使用本專案的環境                | 固定這樣                |
| `--policy.device=mps`                                                           | policy 跑在哪個裝置                                     | `cpu`、`mps`、`cuda`    |

在 Mac 上，`--renderer mirabilis` 改用 [mirabilis](https://github.com/tc-huang/mirabilis) 取代 Newton 的 renderer 渲染相機，每步約 0.08 秒。server 在 mirabilis 的環境裡直接執行，那個環境有 Isaac Lab 但沒有 `websockets`；`lerobot-eval` 的連法同上。

```sh
uv pip install --python <mirabilis>/.venv/bin/python websockets==17.1
PYTHONPATH=src <mirabilis>/.venv/bin/python -m mahjong_lab.scripts.serve --task tray \
  --faces twos --num-envs 2 --physics newton_mjwarp --device cpu \
  --renderer mirabilis --eval-output-dir outputs/eval/<run>
```

`--mirabilis-quality high` 和 `mac` 會加上軟陰影和 dome light，每步多花幾毫秒，是實驗用的；`mac` 會跨幀去雜訊，所以重設後最初幾幀比較雜。

#### 即時看評估

![評估時的 Viser：手臂停在用橘色外框標出的目標牌上方，側邊欄有 task、預設視角和 policy 的兩支相機畫面](assets/media/mahjong_viser_eval.webp)

圖中是目前最好的托盤模型 [`pi05_mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr) 的 `step-030000`（PhysX 上 57/84，[紀錄](experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)），在 CPU 映像檔上跑 Tray7TwosFaces 第一個評估回合的第 220 步左右：夾爪停在目標牌二萬上方。模型照紀錄裡的重現步驟下載；用 `HF_HUB_OFFLINE=1` 時，PaliGemma 的 tokenizer 要先在 Hub cache 裡。

```sh
docker run --rm -p 127.0.0.1:8765:8765 -p 127.0.0.1:8080:8080 -v "$PWD":/workspace:ro \
  -v "$PWD/outputs":/workspace/outputs mahjong-newton-cpu \
  python -m mahjong_lab.scripts.serve --task tray --faces twos --num-envs 1 \
  --physics newton_mjwarp --device cpu --start-offset-deg 5 --settle-steps 10 \
  --host 0.0.0.0 --viz viser --eval-output-dir /workspace/outputs/eval/<run>
# 在 host 的另一個終端機，然後打開 http://localhost:8080
HF_HUB_OFFLINE=1 PYTHONPATH=src uv run lerobot-eval \
  --policy.path=outputs/hub/pi05_mahjong_v1_tray07_twos_vary_nodr/step-030000 \
  --policy.device=mps --policy.dtype=bfloat16 --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --env.discover_packages_path=mahjong_lab.lerobot_plugin --env.type=mahjong \
  --eval.batch_size=1 --eval.n_episodes=1 --output_dir=outputs/eval/<run>_policy
```

畫面要等 `lerobot-eval` 開始 step 才會出現。3D 畫面是物理模擬的狀態，打光照 stage 的方式做（[src/mahjong_lab](src/mahjong_lab/README_zh_hant.md#在瀏覽器預覽-task)）；側邊欄另外顯示第 0 個環境的（[`viser_view.py`](src/mahjong_lab/viser_view.py)）：

- **Task**：指令、目標牌的牌面和 batch，以及回合怎麼結束。
- **Views**：預設視角：手臂左側（一開始的視角）、手臂後方、墊子上方、托盤，以及 `front_cam` 本身的位置。
- **Policy cameras**：policy 收到的 `front_cam` 和 `gripper_cam` 畫面，半尺寸、經 policy 的 processor 之前，每秒最多 10 張。
- 目標牌用橘色外框和上方的箭頭標出。

這些都不在 USD stage 上，任何相機都拍不到，policy 的觀測不受影響。一個回合最多 600 步，在 M5 Max 上每秒約 1.75 步，大約 6 分鐘。這裡的結果不代表模型的表現：這個回合 time out，因為 MuJoCo-Warp 和 Newton 的 renderer 不是它訓練時用的。評估進行時不要按 **Reset Episode** 和 **Pause Simulation**：它們會直接作用在 `lerobot-eval` 正在跑的環境上。

<details>
<summary>這張圖怎麼截的</summary>

這張圖是評估進行時，用 `scripts/media/record_page.py` 從共用 server 網路的 container 以 headless Chromium 截的（[做法](../docker/isaaclab-newton-cpu/README_zh_hant.md#錄製-gif)）；`REC_CLICKS` 關掉 Chromium 的 software WebGL 提示：

```sh
REC_WIDTH=1600 REC_HEIGHT=1100 REC_CLICKS="288,81" docker run --rm \
  --network container:<serve container> -e REC_WIDTH -e REC_HEIGHT -e REC_CLICKS \
  -v "$PWD/scripts/media:/scripts:ro" -v "$PWD/outputs/recordings:/out" \
  mcr.microsoft.com/playwright/python:v1.58.0-noble bash -c '
    pip install -q --target /tmp/pw --break-system-packages playwright==1.58.0
    PYTHONPATH=/tmp/pw python3 /scripts/record_page.py http://localhost:8080 /out 15 1'
```

再把 `outputs/recordings/still.png` 縮成 1200 px 寬的 WebP。

</details>

### 在 vast.ai 上

eval job 在主機上提供任務並對它執行 `lerobot-eval`，可依序評估多個模型或多組 `n_action_steps`，並把結果複製回 `outputs/eval/<name>`。在 community 主機上跑：

```sh
MACHINE=<machine id> cloud/vast/community.sh cloud/jobs/eval.yaml \
  PHYSICS=ovphysx REPO=<owner>/<model> REV=step-030000 NAME=<run> \
  SERVE_ARGS="--settle-steps 10"
# Reach 的評估（`TASK=reach`）用下面這條整理
uv run python -m analysis.reach_eval_summary outputs/eval/<run>/episodes.jsonl
```

和本機不同的部分；`REPO`、`REV`、`NAME`、`PHYSICS`、`SERVE_ARGS` 見上面的對照表：

| 部分                          | 意思                                                                      | 可以換成                                                          |
| ----------------------------- | ------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `MACHINE=<machine id>`        | 要租的 vast.ai community 主機                                             | 或 `OFFER=<offer id>`                                             |
| `cloud/vast/community.sh`     | 在不放任何 secret 的 community 主機上跑 job，跑完把結果複製回來並銷毀主機 | 要用 `vast.py` 的流程見[在 vast.ai 上跑 job](#在-vastai-上跑-job) |
| `cloud/jobs/eval.yaml`        | 要跑的 job                                                                | `dagger.yaml` 等 `cloud/jobs/` 下的 job                           |
| `analysis.reach_eval_summary` | 整理 reach 評估的 `episodes.jsonl`                                        | 只有 `TASK=reach` 需要                                            |

<details>
<summary>相關檔案</summary>

| 檔案                                 | 用途                                                                                               |
| ------------------------------------ | -------------------------------------------------------------------------------------------------- |
| `src/mahjong_lab/scripts/serve.py`   | 把任務提供給 lerobot-eval，並寫出 `episodes.jsonl`                                                 |
| `src/mahjong_lab/viser_view.py`      | `--viz viser` 在 Viser 加上的東西：task、預設視角、目標牌標記、policy 的相機畫面                   |
| `src/mahjong_lab/lerobot_plugin/`    | 讓 lerobot-eval 驅動任務的 LeRobot 環境，`--env.type=mahjong`                                      |
| `src/mahjong_lab/remote/`            | 兩個環境之間的 WebSocket server、client 與傳輸格式                                                 |
| `src/mahjong_lab/lerobot_sim.py`     | LeRobot 的模擬器慣例：資料集的單位、凍結已結束的回合，以及 plugin 對 server 的檢查                 |
| `src/analysis/reach_eval_summary.py` | 整理 reach 評估的 `episodes.jsonl`                                                                 |
| `src/analysis/*_probe.py`            | 訓練好的 policy 的離線 probe：有沒有讀指令、會不會停住等；見[分析](src/analysis/README_zh_hant.md) |
| `cloud/jobs/eval.yaml`               | 以 job 評估模型，可在一台主機上依序評估多個模型或多組 `n_action_steps`                             |

</details>

### 目前的模型

目前訓練出來的 ACT 與 pi0.5，在模擬裡的結果；標「尚未做」的是還沒做。結果是用訓練沒看過的 seed 跑的「成功回合 / 總回合」，引擎、示範資料和步數各不相同，要比較請看各自的紀錄。每個 task 的資料集與全部模型見 [experiments/mahjong](experiments/mahjong/README_zh_hant.md#各-task-的資料集與模型)。

| Task                                   | ACT                                                                                                                                                                                          | pi0.5                                                                                                                                                                                                                                                                                                                                                                       |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Mahjong-Reach1RedFaces-SO101-v1`      | 尚未做                                                                                                                                                                                       | 尚未做                                                                                                                                                                                                                                                                                                                                                                      |
| `Mahjong-Reach7TwosFaces-SO101-v1`     | 尚未做                                                                                                                                                                                       | 60/84 (71 %)，30K 步<br>[`pi05_mahjong_v1_reach07_twos_dart_30k`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_twos_dart_30k)<br>[紀錄](experiments/mahjong/v1_pi05_reach07_twos_dart_zh_hant.md)                                                                                                                                                                |
| `Mahjong-Tray1RedFaces-SO101-v1`       | 31/50 (62 %)，200K 步<br>[`act_mahjong_v1_tray01_red_200k`](https://huggingface.co/tc-huang/act_mahjong_v1_tray01_red_200k)<br>[紀錄](experiments/mahjong/v1_act_tray01_red_zh_hant.md)      | 尚未做                                                                                                                                                                                                                                                                                                                                                                      |
| `Mahjong-Tray7TwosFaces-SO101-v1`      | 尚未做                                                                                                                                                                                       | 57/84 (68 %)，30K 步<br>[`pi05_mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr)<br>[紀錄](experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)<br>加一輪 DAgger 的 [`pi05_mahjong_v1_tray07_twos_split_dagger1`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_split_dagger1)：62/84 (74 %) |
| `Mahjong-Stand1RedFaces-SO101-v1`      | 尚未做                                                                                                                                                                                       | 尚未做                                                                                                                                                                                                                                                                                                                                                                      |
| `Mahjong-Stand7TwosFaces-SO101-v1`     | 尚未做                                                                                                                                                                                       | 尚未做                                                                                                                                                                                                                                                                                                                                                                      |
| `Mahjong-Rack1RedFaces-SO101-v1`       | 84/84 (100 %)，200K 步<br>[`act_mahjong_v1_rack01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_rack01_red)<br>[紀錄](experiments/mahjong/v1_act_rack01_red_zh_hant.md)               | 48/84 (57 %)，15K 步<br>[`pi05_mahjong_v1_rack01_red`](https://huggingface.co/tc-huang/pi05_mahjong_v1_rack01_red)<br>[紀錄](experiments/mahjong/v1_pi05_rack01_red_zh_hant.md)                                                                                                                                                                                             |
| `Mahjong-Rack7TwosFaces-SO101-v1`      | 尚未做                                                                                                                                                                                       | 尚未做                                                                                                                                                                                                                                                                                                                                                                      |
| `Mahjong-StandRack1RedFaces-SO101-v1`  | 22/48 (46 %)，200K 步<br>[`act_mahjong_v1_standrack01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_standrack01_red)<br>[紀錄](experiments/mahjong/v1_act_standrack01_red_zh_hant.md) | 尚未做                                                                                                                                                                                                                                                                                                                                                                      |
| `Mahjong-StandRack7TwosFaces-SO101-v1` | 尚未做                                                                                                                                                                                       | 0/19，20K 步<br>[`pi05_mahjong_v1_standrack07_twos`](https://huggingface.co/tc-huang/pi05_mahjong_v1_standrack07_twos)<br>[紀錄](experiments/mahjong/v1_pi05_standrack07_twos_zh_hant.md)                                                                                                                                                                                   |

## 實機 rollout

### 硬體

| 項目     | 內容                                                                                                                 |
| -------- | -------------------------------------------------------------------------------------------------------------------- |
| 機械手臂 | SO-100，leader 和 follower 各一支，都是 12 V 版本，伺服馬達保留減速齒輪。在 SO-101 推出之前就買了，所以用的是 SO-100 |
| 相機     | 夾爪上一台 Vinmooog 1080p webcam，燈箱裡一台 Logitech C920                                                           |
| 燈箱     | 用白色 PP 板自製、前方開口，頂部一支 Ulanzi 燈管                                                                     |
| 工作區   | A4 黑色泡棉墊，以及自己設計的托盤和牌架                                                                              |
| 3D 列印  | Bambu Lab A1，標準 PLA，印托盤、牌架和相機支架                                                                       |

模擬用的是 SO-101，和實體 SO-100 的落差還沒量過。

托盤和牌架用 Bambu Lab PLA Basic Black 平放列印，不需要支撐：

| 托盤                                                                                                                | 牌架                                                                                                       | 歸零支架                                                                                                                         | 腕部相機支架                                                                                                                                                                                  |
| ------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| <img src="assets/media/mahjong_tray_model.webp" alt="托盤：長邊牆有手指讓位的凹槽" width="200">                     | <img src="assets/media/mahjong_rack7_model.webp" alt="牌架：有低矮前緣、後牆和擋塊的斜坡凹槽" width="200"> | <img src="assets/robots/so_follower/media/zero_jig.jpg" alt="SO-100 放在兩個支架上的零點姿勢" width="200">                       |                                                                                                                                                                                               |
| [`tray_rect_5x3mm.stl`](assets/objects/tray/tray_rect_5x3mm.stl)、[`.3mf`](assets/objects/tray/tray_rect_5x3mm.3mf) | [`rack7.stl`](assets/objects/rack/rack7.stl)，七個牌位                                                     | 兩個支架 `zero_jig_rear.stl` 和 `zero_jig_front.stl`，由 [`build_zero_jig.py`](assets/robots/so_follower/build_zero_jig.py) 產生 | 上游的 `Webcam_Mount_Wrist.stl`，在 [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/README.md) |
| [說明](assets/objects/tray/README_zh_hant.md)                                                                       | [說明](assets/objects/rack/README_zh_hant.md)                                                              | [說明](assets/robots/so_follower/docs/zero_pose_jig_zh_hant.md)                                                                  | [說明](assets/robots/so_follower/docs/wrist_camera_zh_hant.md)                                                                                                                                |

### 前置準備

第一次 rollout 之前，依序：

1. **手臂。** 把手臂放在歸零支架上校正，讓 LeRobot 讀到的角度和模擬一致，以取代 `lerobot-calibrate`（[紀錄](experiments/mahjong/real_robot_zh_hant.md#41-關節校正)）：

   ```sh
   uv run scripts/real/so_follower_home.py --port <port> --id so100_sim
   ```

2. **場景。** 墊子、托盤和牌架照 `assets/scenes/mahjong/layout.json` 的位置擺進燈箱。要檢查手臂相對墊子站的位置，就用固定夾爪的尖端去碰墊子上[棋盤格](experiments/mahjong/results/camera_calib/calib.io_CHECKERBOARD_297x210_8x11_20.pdf)的角；`touch_pad.py` 會印出把手臂擺回去要做的移動：

   ```sh
   uv run scripts/real/touch_pad.py --port <port> --id so100_sim --margins-mm 45 40 28 28
   ```

3. **相機。** 兩台相機的內參各校正一次（見[相機校正](#相機校正)），再把真實相機和模擬的對齊（[scripts/real](scripts/real/README_zh_hant.md#對照實機相機)）：

   ```sh
   uv run scripts/real/locate_front_cam.py --camera 0 \
     --intrinsics experiments/mahjong/results/camera_calib/front_cam/intrinsics.json \
     --margins-mm 45 40 28 28
   uv run scripts/real/compare_camera.py --camera 1 --key gripper_cam \
     --intrinsics experiments/mahjong/results/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
     --dataset <dataset> --episode 0 --frame 0
   ```

| 擺放 `front_cam`                                                                                                                                                                       | 檢查 `gripper_cam`，已對齊                                                                                                                                                                     | 檢查 `gripper_cam`，沒對齊                                                                                                    |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| <img src="experiments/mahjong/results/locate_front_cam/20261010-160617_located.png" alt="locate_front_cam.py：偵測到的紅色角點疊在綠色的模擬角點上，並顯示對齊要做的移動" width="320"> | <img src="experiments/mahjong/results/compare_camera/20261010-161515_gripper_cam_blend.png" alt="compare_camera.py：真實畫面經模擬鏡頭重新映射後，疊在模擬畫面上，夾爪和方格重合" width="320"> | <img src="assets/media/mahjong_gripper_cam_misaligned.webp" alt="同一張疊圖但真實畫面被移位：夾爪和方格出現兩次" width="320"> |

`locate_front_cam.py` 會印出真實相機要移動、傾斜多少才能讓角點對上模擬角點。`compare_camera.py` 把真實畫面經模擬鏡頭重新映射後，疊在模擬畫面上；對齊時夾爪和方格會重合。第三張是把已對齊的那張的真實畫面手動移位（右 26 px、下 16 px），用來呈現支架鬆動時的樣子，不是實拍。

### 執行 policy

policy 在接著實體 SO-100 的電腦上、在 uv 環境裡執行；目前用的是 Mac 的 MPS。

用 `scripts/real/rollout_sim_lens.py` 執行 `lerobot-rollout`：每台相機的畫面先換算到模擬的鏡頭，加上 `--sim-start` 時每個回合都從模擬的休息姿勢開始，pi0.5 需要這一步：

```sh
uv run scripts/real/rollout_sim_lens.py \
  --lens front_cam=experiments/mahjong/results/camera_calib/front_cam/intrinsics.json \
  --lens gripper_cam=experiments/mahjong/results/camera_calib/gripper_cam/intrinsics.json,rotate180 \
  --sim-start \
  --robot.type=so100_follower --robot.port=<port> --robot.id=so100_sim \
  --robot.cameras="{front_cam: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, gripper_cam: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, rotation: 180}}" \
  --policy.path=<checkpoint> --inference.type=sync --policy.n_action_steps=10 \
  --strategy.type=base --task="Point at the Two Dots tile." --duration=10
```

除了 `--lens` 和 `--sim-start`，其他參數都是 `lerobot-rollout` 的；RTC 等其他選項見這支腳本的 docstring。目前為止的實機測試和遇到的問題記在 [experiments/mahjong](experiments/mahjong/README_zh_hant.md)。

<details>
<summary>相關檔案</summary>

| 檔案                                                                                  | 用途                                                               |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `assets/robots/so_follower/build_zero_jig.py`                                         | 把手臂固定在模擬零點姿勢的列印治具                                 |
| `scripts/real/so_follower_zero_pose.py`、`so_follower_home.py`、`so_follower_read.py` | 印出模擬的零點姿勢；依它校正手臂；讀回手臂的角度                   |
| `scripts/real/calibrate_camera.py`、`compare_camera.py`、`locate_front_cam.py`        | webcam 內參；把即時畫面疊在模擬畫面上；量出 `front_cam` 的位置     |
| `scripts/real/touch_pad.py`、`hold_pose.py`                                           | 手臂相對墊子的位置；讓手臂停在資料集某一幀的狀態                   |
| `scripts/real/rollout_sim_lens.py`                                                    | 執行 rollout                                                       |
| `src/models/split_camera.py`、`src/data/lerobot_format.py`、`src/mahjong_lab/assets/` | rollout 從 `src/` 用到的部分：pi0.5 的切圖、資料集的單位、休息姿勢 |
| `experiments/mahjong/real_robot_zh_hant.md`                                           | 校正、相機與第一次 rollout 的紀錄                                  |

</details>

## 目錄

```text
mahjong/
├── src/
│   ├── mahjong_lab/   v1 麻將任務、scripted policy 與錄製，給 Isaac Lab 用
│   │   └── remote/    WebSocket 評估的 server、client 與傳輸格式
│   ├── data/          資料集轉換
│   ├── models/        VLA policy 的輸入處理
│   ├── analysis/      訓練好的 policy 的離線 probe，以及評估結果的整理
│   └── vlabench/      在 VLABench 上評估 LeRobot checkpoint
├── archive/v0/        v0，第一版燈箱環境，已封存、不再執行
├── experiments/       實驗紀錄；還沒做的草稿在 todo/
├── assets/            手臂、牌、托盤、牌架與場景的 USD 與 STL
├── scripts/           素材建置、實機校正與 rollout、訓練的包裝腳本
├── cloud/             雲端 GPU 上的訓練、錄製與評估，用 vast.ai
├── docker/            裝好本專案的 CPU Isaac Lab image
└── tests/             pytest；需要 Isaac Lab 的測試在 Isaac Lab 以外會自動跳過
```
