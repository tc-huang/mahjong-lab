# mahjong

[English](README.md) | 繁體中文

SO-101 麻將專案：Isaac Lab 任務、scripted 示範、從示範錄成的 LeRobot 資料集、用這些資料訓練的 policy，以及實機測試。[最上層的 README](../README_zh_hant.md) 整理了結果；產生這些結果的東西都在這個資料夾裡。

## 安裝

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

本機的 Isaac Lab 環境是裝好本專案的 CPU image：

```sh
docker build -t isaaclab3-newton-cpu:v3.0.0 ../docker/isaaclab-newton-cpu
docker build -t mahjong-newton-cpu --build-context project=. ../docker/mahjong-newton-cpu
docker run --rm -v "$PWD":/workspace:ro mahjong-newton-cpu isaaclab list_envs
```

image 以 [`docker/isaaclab-newton-cpu`](../docker/isaaclab-newton-cpu/README_zh_hant.md) 為基礎。vast.ai 的 job 不需要安裝：它們把 `src/` 加進 Python 路徑。在其他 Isaac Lab 環境裡，只安裝 `mahjong_lab` 套件：`uv pip install --python <isaaclab python> --no-deps -e .`。

### 為什麼要兩個環境

LeRobot 和 Isaac Lab 不能裝在同一個 Python 環境：LeRobot 把 `numpy` 限制在 Isaac Lab 所附版本以下。

| 套件    | 目前釘住的 LeRobot 的要求 | Isaac Lab 的 uv 專案（`v3.0.0`） |
| ------- | ------------------------- | -------------------------------- |
| `numpy` | `>=2.0.0,<2.3.0`          | 2.5.1                            |

2026-10-31 檢查：版本是 `v3.0.0` CPU 映像檔實際 import 到的，要求上限在釘住的 commit 和 LeRobot 的 `main` 上的 `pyproject.toml` 相同。

所以專案維持兩個環境，彼此不互相 import：Isaac Lab 的環境跑 task、scripted policy 與錄製，這個 uv 專案負責轉換 LeRobot 資料集與訓練。兩邊透過檔案交換資料（錄下的回合存成 HDF5）；評估時，task 在 Isaac Lab 的環境裡當成 server，這個專案的 `lerobot-eval` 透過 `src/mahjong_lab/remote/` 驅動它，tensor 以 safetensors 格式經 WebSocket 傳輸。

## 任務

SO-101 依指令在 light box 裡操作麻將牌。共有五個任務，每個任務都有一張牌（紅中，`1RedFaces`）和七張牌（二的牌面，`7TwosFaces`）兩個版本，七張牌的版本由指令指名要處理哪一張：

| 任務      | 手臂做什麼                   | 指令                                                |
| --------- | ---------------------------- | --------------------------------------------------- |
| Reach     | 停在指名的牌上方             | `Point at the {name} tile.`                         |
| Tray      | 夾起指名的牌，放進托盤       | `Pick up the {name} tile and place it in the tray.` |
| Stand     | 夾起指名的牌，把它立起來     | `Stand the {name} tile up.`                         |
| Rack      | 把已經立在立牌點的牌放進牌架 | `Put the {name} tile in the rack.`                  |
| StandRack | 把指名的牌立起來，再放進牌架 | `Put the {name} tile in the rack.`                  |

| 任務      | 1 張牌（紅中）                                                                                           | 7 張牌（二的牌面）                                                                                |
| --------- | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| Reach     |                                                                                                          | <img src="assets/media/mahjong_v1_reach07_twos.webp" alt="Reach，7 張牌：East Wind" width="400">  |
| Tray      | <img src="assets/media/mahjong_v1_tray01_red.webp" alt="Tray，1 張牌：Red Dragon" width="400">           | <img src="assets/media/mahjong_v1_tray07_twos.webp" alt="Tray，7 張牌：White Dragon" width="400"> |
| Stand     | <img src="assets/media/mahjong_v1_stand01_red.webp" alt="Stand，1 張牌：Red Dragon" width="400">         | <img src="assets/media/mahjong_v1_stand07_twos.webp" alt="Stand，7 張牌：East Wind" width="400">  |
| Rack      | <img src="assets/media/mahjong_v1_rack01_red.webp" alt="Rack，1 張牌：Red Dragon" width="400">           | <img src="assets/media/mahjong_v1_rack07_twos.webp" alt="Rack，7 張牌：East Wind" width="400">    |
| StandRack | <img src="assets/media/mahjong_v1_standrack01_red.webp" alt="StandRack，1 張牌：Red Dragon" width="400"> |                                                                                                   |

每個資料集的第 0 回合：左邊是 `front_cam`，右邊是 `gripper_cam`，是 policy 看到的畫面，實際速度播放。

這十個任務的 scripted 示範都在 Hub 的集合 [Mahjong v1 sim demonstrations](https://huggingface.co/collections/tc-huang-mahjong/mahjong-v1-sim-demonstrations)；用它們訓練的模型見 [experiments/mahjong](experiments/mahjong/README_zh_hant.md#各-task-的資料集與模型)。各任務的定義、成功與失敗見 [tasks](src/mahjong_lab/tasks/README_zh_hant.md)。

| 任務      | Task ID                                | 牌數 | 示範資料                                                                                                                      |
| --------- | -------------------------------------- | ---- | ----------------------------------------------------------------------------------------------------------------------------- |
| Reach     | `Mahjong-Reach1RedFaces-SO101-v1`      | 1    | 尚無                                                                                                                          |
| Reach     | `Mahjong-Reach7TwosFaces-SO101-v1`     | 7    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_reach07_twos_ovphysx_perturb_off5_mirabilis-mac)         |
| Tray      | `Mahjong-Tray1RedFaces-SO101-v1`       | 1    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_tray01_red_ovphysx_detour_vary_off5_mirabilis-mac)       |
| Tray      | `Mahjong-Tray7TwosFaces-SO101-v1`      | 7    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_mirabilis-mac)      |
| Stand     | `Mahjong-Stand1RedFaces-SO101-v1`      | 1    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand01_red_ovphysx_detour_vary_off5_mirabilis-mac)      |
| Stand     | `Mahjong-Stand7TwosFaces-SO101-v1`     | 7    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand07_twos_ovphysx_detour_vary_off5_mirabilis-mac)     |
| Rack      | `Mahjong-Rack1RedFaces-SO101-v1`       | 1    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_rack01_red_ovphysx_detour_vary_off5_mirabilis-mac)       |
| Rack      | `Mahjong-Rack7TwosFaces-SO101-v1`      | 7    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_rack07_twos_ovphysx_detour_vary_off5_mirabilis-mac)      |
| StandRack | `Mahjong-StandRack1RedFaces-SO101-v1`  | 1    | [資料集](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand_rack01_red_ovphysx_detour_vary_off5_mirabilis-mac) |
| StandRack | `Mahjong-StandRack7TwosFaces-SO101-v1` | 7    |                                                                                                                               |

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

拍 20 到 30 張棋盤格，按 `q` 校正並在旁邊寫出 `intrinsics.json`。完整步驟見 [scripts/real](scripts/real/README_zh_hant.md)。只有換相機或鏡頭才需要重新校正：模擬直接讀已提交的數值。

| 校正用的畫面                                                                                                                                | 擺放 `front_cam`                                                                                                                                                                       | 檢查 `gripper_cam`                                                                                                                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| <img src="experiments/mahjong/results/camera_calib/gripper_cam/030.png" alt="夾爪 webcam 看到的棋盤格，是校正時存下的畫面之一" width="320"> | <img src="experiments/mahjong/results/locate_front_cam/20261010-160617_located.png" alt="locate_front_cam.py：偵測到的紅色角點疊在綠色的模擬角點上，並顯示對齊要做的移動" width="320"> | <img src="experiments/mahjong/results/compare_camera/20261010-161515_gripper_cam_blend.png" alt="compare_camera.py：真實畫面經模擬鏡頭重新映射後，疊在模擬畫面上" width="320"> |

`calibrate_camera.py` 會在每張畫面上畫出偵測到的角點；`locate_front_cam.py` 會印出真實 `front_cam` 要移動、傾斜多少才能讓角點對上模擬角點；`compare_camera.py` 把真實畫面經模擬鏡頭重新映射後，疊在模擬畫面上。

相關檔案：

| 檔案                                                    | 角色                                       |
| ------------------------------------------------------- | ------------------------------------------ |
| `scripts/real/calibrate_camera.py`                      | 用棋盤格影像算 webcam 的內參               |
| `scripts/real/compare_camera.py`、`locate_front_cam.py` | 即時畫面疊在模擬畫面上；`front_cam` 的位置 |
| `assets/scenes/mahjong/layout.json`                     | 模擬鏡頭和相機的擺放                       |
| `experiments/mahjong/results/camera_calib/`             | 兩台相機校正出的內參                       |

## 物理驗收

scripted policy 在錄任何資料之前，要先在資料集將錄製的物理引擎上通過驗收：讓它在多個環境裡跑任務，成功回合數至少是全部減 3（可用 `ACCEPT_MIN` 調整），而且沒有推動任何一張牌，才算通過。PhysX 是算數的引擎；Newton MuJoCo-Warp 的接觸和摩擦不同，所以它的結果只檢查程式，不代表資料。

下表是成功回合數除以執行回合數，每個 task ID 用相同選項跑一次 accept job；還沒跑的格子留空：

| Task ID                                | PhysX | Newton MuJoCo-Warp |
| -------------------------------------- | ----- | ------------------ |
| `Mahjong-Reach1RedFaces-SO101-v1`      |       |                    |
| `Mahjong-Reach7TwosFaces-SO101-v1`     |       |                    |
| `Mahjong-Tray1RedFaces-SO101-v1`       |       |                    |
| `Mahjong-Tray7TwosFaces-SO101-v1`      |       |                    |
| `Mahjong-Stand1RedFaces-SO101-v1`      |       |                    |
| `Mahjong-Stand7TwosFaces-SO101-v1`     |       |                    |
| `Mahjong-Rack1RedFaces-SO101-v1`       |       |                    |
| `Mahjong-Rack7TwosFaces-SO101-v1`      |       |                    |
| `Mahjong-StandRack1RedFaces-SO101-v1`  |       |                    |
| `Mahjong-StandRack7TwosFaces-SO101-v1` |       |                    |

更早的執行（多半是已被取代的 `Reach{N}` 任務）在[驗收結果](src/mahjong_lab/docs/implementation_zh_hant.md#驗收結果)和各任務的文件。

### 本機

[`docker/mahjong-newton-cpu`](../docker/mahjong-newton-cpu/Dockerfile) 的 CPU image 在 Newton MuJoCo-Warp 上跑 scripted policy，檢查的是程式和流程，不代表資料。image 的建法見 [src/mahjong_lab](src/mahjong_lab/README_zh_hant.md#在瀏覽器預覽-task)，然後在 `mahjong/` 下：

```sh
# 托盤任務的 policy；Newton 上牌會穿過托盤，所以用 --pick-only 只判斷夾取
docker run --rm -v "$PWD":/workspace:ro mahjong-newton-cpu \
  python -m mahjong_lab.scripts.run_tray --faces twos --envs 2 --episodes 2 \
  --start-offset-deg 5 --detour --vary --pick-only --physics newton_mjwarp --device cpu
# 不需要 Isaac Lab 的測試
uv run pytest
```

其他任務用同樣的選項，換成各自的工具：`run_reach.py`、`run_stand.py`，以及 `run_rack.py --task rack` 或 `--task stand_rack`。每個都會印出回合怎麼結束，有回合沒成功就以 1 結束。

### 在 vast.ai 上

accept job 在租來的 GPU 上用 PhysX 跑同一個工具。它的 `RECORD_ARGS` 和錄製 job 相同，所以寫出的驗收紀錄就是錄製 job 要找的那一份：

| Task ID                                | `RECORD_ARGS`                                                         |
| -------------------------------------- | --------------------------------------------------------------------- |
| `Mahjong-Reach1RedFaces-SO101-v1`      | `--num-tiles 1 --faces red --perturb --start-offset-deg 5`            |
| `Mahjong-Reach7TwosFaces-SO101-v1`     | `--num-tiles 7 --faces twos --perturb --start-offset-deg 5`           |
| `Mahjong-Tray1RedFaces-SO101-v1`       | `--task tray --faces red --detour --vary --start-offset-deg 5`        |
| `Mahjong-Tray7TwosFaces-SO101-v1`      | `--task tray --faces twos --detour --vary --start-offset-deg 5`       |
| `Mahjong-Stand1RedFaces-SO101-v1`      | `--task stand --faces red --detour --vary --start-offset-deg 5`       |
| `Mahjong-Stand7TwosFaces-SO101-v1`     | `--task stand --faces twos --detour --vary --start-offset-deg 5`      |
| `Mahjong-Rack1RedFaces-SO101-v1`       | `--task rack --faces red --detour --vary --start-offset-deg 5`        |
| `Mahjong-Rack7TwosFaces-SO101-v1`      | `--task rack --faces twos --detour --vary --start-offset-deg 5`       |
| `Mahjong-StandRack1RedFaces-SO101-v1`  | `--task stand_rack --faces red --detour --vary --start-offset-deg 5`  |
| `Mahjong-StandRack7TwosFaces-SO101-v1` | `--task stand_rack --faces twos --detour --vary --start-offset-deg 5` |

```sh
uv run python cloud/vast/vast.py --state accept launch --commit <sha> \
  --task cloud/jobs/accept.yaml --env ACCEPT_EULA=Y \
  --env RECORD_ARGS="<該任務的 RECORD_ARGS>" \
  --env HUB_DATASET=tc-huang-mahjong --yes
# 在 community 主機上跑，結果會複製回 outputs/accept
MACHINE=<id> cloud/vast/community.sh cloud/jobs/accept.yaml \
  RECORD_ARGS="<該任務的 RECORD_ARGS>" HUB_DATASET=tc-huang-mahjong
```

加上 `--env PHYSICS=newton_mjwarp` 就改在 Newton 上驗收。程式碼是 `--commit` 那一版，所以啟動前要先 commit，沒 commit 的東西不會帶上去，`community.sh` 遇到有未 commit 修改的工作目錄會直接拒絕。

accept job 會寫出 `outputs/accept/<key>.json`，記錄 policy、引擎、程式的 commit、GPU，以及回合怎麼結束；同一份檔案也會放進 Hub 資料集的 `acceptance/`。錄製 job 會依自己的 `RECORD_ARGS`、引擎和程式去找這份檔案，找不到或驗收失敗時，會在錄製之前以 3 結束，除非設定 `SKIP_ACCEPTANCE=1`。StandRack 的驗收在 PhysX 上花了 76 分鐘。

可以單獨執行的小檢查：

- 在 Isaac Lab 的環境裡用 `--physics isaacsim_physx --device cuda:0` 對指定引擎跑 `pytest`；需要 Isaac Lab 的測試在其他環境會自動跳過。
- `python -m mahjong_lab.scripts.smoke`：手臂停在休息姿勢，量牌漂移多少，以及引擎用了多少接觸約束、離上限多遠。

檔案：

| 檔案                                             | 角色                                                                           |
| ------------------------------------------------ | ------------------------------------------------------------------------------ |
| `cloud/jobs/accept.py`、`accept.yaml`            | 在任何平台上以 job 執行的驗收，和它的紀錄                                      |
| `src/mahjong_lab/scripts/run_*.py`、`smoke.py`   | 各任務的 scripted policy，以及靜止手臂的漂移和約束檢查                         |
| `src/mahjong_lab/scripts/check_*.py`             | reach、夾取、立牌、牌架和相機架的幾何檢查，寫入 `assets/scenes/mahjong/*.json` |
| `src/mahjong_lab/docs/implementation_zh_hant.md` | 每次驗收的執行，附引擎、日期和費用                                             |

## 資料蒐集

示範資料由任務的 scripted policy 在 GPU 上用 PhysX 錄製，目前所有的資料集都是這樣錄的。Isaac Lab 的 recorder 分批寫出 HDF5；加上 `--root` 時，uv 環境會在下一批錄製的同時，把上一批轉成 LeRobot 資料集。

```sh
# Reach：twos 牌面的 7 張牌，加上起始姿勢偏移與懸停擾動
python -m mahjong_lab.scripts.record --num-tiles 7 --faces twos --episodes 1000 \
  --start-offset-deg 5 --perturb --envs 20 --root dataset \
  --physics isaacsim_physx --device cuda:0
# 托盤任務，Tray7TwosFaces
python -m mahjong_lab.scripts.record --task tray --episodes 1000 --start-offset-deg 5 \
  --envs 20 --root dataset --physics isaacsim_physx --device cuda:0
```

各選項、公開的資料集和錄製的成本見[錄製](src/mahjong_lab/docs/recording_zh_hant.md)。租用 GPU 時，先跑 accept job、再跑 record job（[jobs](cloud/jobs/README_zh_hant.md)），由 `cloud/vast/vast.py` 啟動，community 主機則透過 `cloud/vast/community.sh`（[vast](cloud/vast/README_zh_hant.md#在-community-主機上跑-job)）。`src/data/push_to_hub.py` 會把資料集上傳到 Hugging Face Hub。在 Mac 上，加 `--renderer mirabilis` 可以像[評估](#在模擬中評估)時一樣用 mirabilis 渲染相機；MuJoCo-Warp 上托盤放不進去，所以這樣只能錄 reach 任務。

相關檔案：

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

## 模型訓練

policy 在 uv 環境裡用 LeRobot 訓練，資料集可以在本機，也可以在 Hub 上。ACT、PI0、PI0.5、SmolVLA 和 Multi-Task DiT 透過 `scripts/train_lerobot.sh`。

```sh
# 本機
DATASET_ROOT=dataset/mahjong_v1/reach07_twos scripts/train_lerobot.sh act

# 在 96 GB 的 vast.ai GPU 上訓練 pi0.5，每個 checkpoint 推到 Hub
uv run python cloud/vast/vast.py launch --commit <sha> --task cloud/jobs/train_pi05.yaml \
  --env DATASET=mahjong_v1_reach07_twos_dart \
  --env DATASET_REPO=tc-huang/mahjong_v1_reach07_twos_dart \
  --env AMP=bf16 \
  --env HUB_REPO=tc-huang/<model repo> --yes
```

雲端 task 用 [`cloud/vast/vast.py`](cloud/vast/README_zh_hant.md) 在 vast.ai 上跑。每次訓練的設定、費用與結果記在 [experiments/mahjong](experiments/mahjong/README_zh_hant.md)。

相關檔案：

| 檔案                                                      | 用途                                                                            |
| --------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `scripts/train_lerobot.sh`                                | 帶本專案預設參數的 lerobot-train，用於 ACT、PI0、PI0.5、SmolVLA、Multi-Task DiT |
| `scripts/lerobot_train_mahjong.py`                        | 分切相機 checkpoint 與 MPS 訓練處理；bf16 使用 LeRobot 原生參數                 |
| `src/models/split_camera.py`                              | 把 `front_cam` 切成兩塊給 pi0.5 看的 preprocessor step                          |
| `src/data/global_quantiles.py`、`src/data/hover_dwell.py` | 用資料集的所有幀算 quantile 統計；擾動示範中懸停等待的訓練錨點                  |
| `cloud/vast/vast.py`、`cloud/jobs/train_*.yaml`           | vast.ai 上的訓練 task                                                           |

## 在模擬中評估

`mahjong_lab.scripts.serve` 在 Isaac Lab 的環境裡執行任務，uv 環境的 `lerobot-eval` 透過 WebSocket 連過來評估；`serve` 會自己啟動 `lerobot-eval`，並把每個回合的結果寫進 `outputs/eval/<task>_<時間>/episodes.jsonl`，或 `--eval-output-dir` 指定的位置。

```sh
# Reach，在 GPU pod 上：7 張牌、42 個環境、126 回合
python -m mahjong_lab.scripts.serve --num-tiles 7 --num-envs 42 \
  --lerobot-eval <pretrained_model> --n-episodes 126 \
  --physics isaacsim_physx --device cuda:0
# 只有一張紅中的托盤任務
python -m mahjong_lab.scripts.serve --task tray --faces red --num-envs 25 \
  --lerobot-eval <pretrained_model> --n-episodes 100 \
  --physics isaacsim_physx --device cuda:0

uv run python -m analysis.reach_eval_summary outputs/eval/<run>/episodes.jsonl
```

評估的 seed 從 1,000,000 起，和錄製的分開；預設的 `--stratify` 讓每種牌面當目標的次數相同。其他選項見 [`serve.py`](src/mahjong_lab/scripts/serve.py) 的 docstring。模型也可以用 eval job（`cloud/jobs/eval.yaml`）評估，在 vast.ai 的 community 主機上則透過 `cloud/vast/community.sh`（[vast](cloud/vast/README_zh_hant.md#在-community-主機上跑-job)）。

任務照 LeRobot 的慣例提供，和 LeRobot 的 simulator server（[huggingface/lerobot#4888](https://github.com/huggingface/lerobot/pull/4888)）提供模擬器的方式相同：觀測和控制的關節都用 SO-101 資料集的單位，已結束的回合凍結到整個 batch reset 為止（[`lerobot_sim.py`](src/mahjong_lab/lerobot_sim.py)）。rollout 開始前，plugin 會拒絕宣告其他慣例的 server，例如這個慣例之前、用弧度的舊版 server。

在這台電腦上，可以用 CPU 映像檔（[src/mahjong_lab](src/mahjong_lab/README_zh_hant.md#在瀏覽器預覽-task)）提供任務，給 uv 環境裡的 policy 評估：不加 `--lerobot-eval` 時，`serve.py` 會等待 host 上啟動的 `lerobot-eval` 連進來。MuJoCo-Warp 和 Newton 的 renderer 跟目前所有資料集錄製時用的 PhysX、RTX 不同，所以這只能檢查 policy 的整條管線，不能看成功率；兩個環境每步約 0.8 秒。加上 `--viz viser` 可以即時看（[即時看評估](#即時看評估)）。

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

在 Mac 上，可以加 `--renderer mirabilis` 改用 [mirabilis](https://github.com/tc-huang/mirabilis) 以 Metal 光線追蹤渲染相機。它預設的 `newton` 畫質和 Newton 的 renderer 逐像素相同，兩個環境每步從約 0.8 秒降到約 0.08 秒，因為原本九成的時間花在渲染。物理仍是 MuJoCo-Warp，所以一樣只能檢查整條管線。server 直接在 mirabilis 的環境裡執行，這個環境有 Isaac Lab，但沒有 `websockets`（在那裡執行 `uv sync` 會再把它移除）；`lerobot-eval` 的連法同上。

```sh
uv pip install --python <mirabilis>/.venv/bin/python websockets==17.1
PYTHONPATH=src <mirabilis>/.venv/bin/python -m mahjong_lab.scripts.serve --task tray \
  --faces twos --num-envs 2 --physics newton_mjwarp --device cpu \
  --renderer mirabilis --eval-output-dir outputs/eval/<run>
```

`--mirabilis-quality high` 和 `mac` 是實驗用的。兩者都會加上軟陰影、dome light 和 USD 材質，兩個環境每步的渲染比 `newton` 分別多約 15 和 8 毫秒；畫面因此離訓練用的 RTX 影像多近，還沒量過。`mac` 會跨 frame 降噪與放大，所以每個 frame 都受前面的 frame 影響，reset 後的前幾個 frame 也比較雜。

### 即時看評估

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

相關檔案：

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

## 硬體

| 項目     | 內容                                                                                                                 |
| -------- | -------------------------------------------------------------------------------------------------------------------- |
| 機械手臂 | SO-100，leader 和 follower 各一支，都是 12 V 版本，伺服馬達保留減速齒輪。在 SO-101 推出之前就買了，所以用的是 SO-100 |
| 相機     | 夾爪上一台 Vinmooog 1080p webcam，燈箱裡一台 Logitech C920                                                           |
| 燈箱     | 用白色 PP 板自製、前方開口，頂部一支 Ulanzi 燈管                                                                     |
| 工作區   | A4 黑色泡棉墊，以及自己設計的托盤和牌架                                                                              |
| 3D 列印  | Bambu Lab A1，標準 PLA，印托盤、牌架和相機支架                                                                       |

模擬用的是 SO-101，和實體 SO-100 的落差還沒量過。

## 實機 rollout

policy 在接著實體 SO-100 的電腦上、在 uv 環境裡執行；目前用的是 Mac 的 MPS。第一次 rollout 之前：

1. 校正手臂，讓 LeRobot 讀到的角度和模擬一致：把手臂放在零點治具上，以取代 `lerobot-calibrate`：`uv run scripts/real/so_follower_home.py --port <port> --id so100_sim`（[experiments/mahjong](experiments/mahjong/real_robot_zh_hant.md#41-關節校正)）。
2. 校正兩台相機的內參，並把 `front_cam` 擺到模擬裡那台相機的位置（[scripts/real](scripts/real/README_zh_hant.md#對照實機相機)）。

接著用 `scripts/real/rollout_sim_lens.py` 執行 `lerobot-rollout`：每台相機的畫面先換算到模擬的鏡頭，加上 `--sim-start` 時每個回合都從模擬的休息姿勢開始，pi0.5 需要這一步：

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

相關檔案：

| 檔案                                                                                  | 用途                                                               |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `assets/robots/so_follower/build_zero_jig.py`                                         | 把手臂固定在模擬零點姿勢的列印治具                                 |
| `scripts/real/so_follower_zero_pose.py`、`so_follower_home.py`、`so_follower_read.py` | 印出模擬的零點姿勢；依它校正手臂；讀回手臂的角度                   |
| `scripts/real/calibrate_camera.py`、`compare_camera.py`、`locate_front_cam.py`        | webcam 內參；把即時畫面疊在模擬畫面上；量出 `front_cam` 的位置     |
| `scripts/real/touch_pad.py`、`hold_pose.py`                                           | 手臂相對墊子的位置；讓手臂停在資料集某一幀的狀態                   |
| `scripts/real/rollout_sim_lens.py`                                                    | 執行 rollout                                                       |
| `src/models/split_camera.py`、`src/data/lerobot_format.py`、`src/mahjong_lab/assets/` | rollout 從 `src/` 用到的部分：pi0.5 的切圖、資料集的單位、休息姿勢 |
| `experiments/mahjong/real_robot_zh_hant.md`                                           | 校正、相機與第一次 rollout 的紀錄                                  |

## 目錄

| 目錄                                                  | 內容                                                                   |
| ----------------------------------------------------- | ---------------------------------------------------------------------- |
| `src/mahjong_lab/`                                    | v1 麻將任務、scripted policy 與錄製，給 Isaac Lab 用                   |
| `archive/v0/`                                         | v0，第一版燈箱環境，跑在 Newton 與 Isaac Lab 上，已封存、不再執行      |
| `src/mahjong_lab/remote/`、`src/data/`、`src/models/` | LeRobot 這一側：透過 WebSocket 評估、資料集轉換、VLA policy 的輸入處理 |
| `src/analysis/`                                       | 訓練好的 policy 的離線 probe，以及評估結果的整理                       |
| `src/vlabench/`                                       | 在 VLABench 上評估 LeRobot checkpoint                                  |
| `experiments/`                                        | 實驗紀錄：設定、結果、費用與出過的問題；還沒做的草稿在 `todo/`         |
| `assets/`                                             | 手臂、牌、托盤、牌架與場景的 USD 與 STL                                |
| `scripts/`                                            | 素材建置、實機校正與 rollout、訓練的包裝腳本                           |
| `cloud/`                                              | 雲端 GPU 上的訓練、錄製與評估，用 vast.ai                              |
| `tests/`                                              | pytest；需要 Isaac Lab 的測試在 Isaac Lab 以外會自動跳過               |

courses 共用的 Isaac Lab 映像檔，以及 RunPod 上的 Isaac Lab task，留在外面的 [`../docker`](../docker) 與 [`../skypilot/isaac`](../skypilot/isaac)。
