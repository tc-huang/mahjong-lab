# v0 燈箱：資料蒐集、訓練與評估的做法

> [!NOTE]
> 這份是中文的實驗紀錄。各實驗的摘要與索引見 [麻將實驗](README_zh_hant.md)（[English](README.md)）。

## 1. 資料蒐集

在 `isaaclab` 叢集上用 Isaac Lab（PhysX、RTX）跑 scripted policy，把成功的回合錄成 LeRobot 資料集，再拉回本機。

### 1.1 Scripted policy

在 Isaac Lab 裡跑任務對應的 Newton scripted policy，所有環境同步推進，關掉任務的 termination，最後用任務的成功判定判定成敗。

**相關檔案**

- `archive/v0/src/env/lightbox/isaaclab/scripted.py`：runner。`--video_dir` 錄兩台相機的影片，`--viewport_video_dir` 錄 Kit viewport，`--hdf5_file` 用 Isaac Lab 的 recorder 錄 HDF5（見[錄製 HDF5](#13-錄製-hdf5)）。
- `archive/v0/src/env/lightbox/newton/pick_place.py`、`stand_tile.py`、`rack.py`：各 task 用的 policy，連同運動學和擺牌方式都直接沿用。
- `archive/v0/src/env/lightbox/isaaclab/terminations.py`：成功判定。
- `archive/v0/scripts/newton/benchmark_newton_tasks.sh`：在自寫模擬上每個 task 連跑 100 回合。

**指令**

```sh
# Cloud GPU, PhysX, watched on the VNC display
archive/cloud/skypilot/isaaclab/lab.sh gui -m env.lightbox.isaaclab.scripted \
  --task <id> --num_envs 4 --viz kit

# Local CPU image, Newton MuJoCo-Warp
docker run --rm -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/src -w /workspace isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.isaaclab.scripted \
  --task <id> --num_envs 4 --device cpu --viz none physics=newton_mjwarp
```

#### 結果

同一套 scripted policy 跑在三種模擬上，都在 seed 0 下執行，手臂用 STS3215 伺服馬達模型。前兩種都透過 Newton 物理引擎，差別在底層的求解器：自寫模擬（`archive/v0/src/env/lightbox/newton/`）用 MuJoCo C，Isaac Lab 的 `newton_mjwarp` 用 MuJoCo-Warp，都在本機 CPU image 裡執行。第三種是 Isaac Lab 的 PhysX（`isaacsim_physx`），在 SkyPilot 租的 RunPod A40 上執行。表中是「成功回合數 / 總回合數」。

| Task        | 自寫模擬（Newton + MuJoCo C） | Isaac Lab（Newton + MuJoCo-Warp） | Isaac Lab（PhysX） |
| ----------- | ----------------------------- | --------------------------------- | ------------------ |
| ReachSingle | 100/100                       | 4/4                               | 4/4                |
| ReachFixed  | 100/100                       | 4/4                               | 4/4                |
| ReachRandom | 100/100                       | 4/4                               | 4/4                |
| TrayRound   | 100/100                       | 0/4（4 回合全部失敗）             | 4/4                |
| TrayRect    | 100/100                       | 0/4（4 回合全部失敗）             | 4/4                |
| Stand       | 100/100                       | 0/4（4 回合全部失敗）             | 4/4                |
| RackOne     | 100/100                       | 0/4（4 回合全部失敗）             | 4/4                |
| RackTwo     | 99/100                        | 0/4（4 回合全部失敗）             | 4/4                |

- 自寫模擬每個 task 連續跑 100 回合（`archive/v0/scripts/newton/benchmark_newton_tasks.sh`），每回合的牌位置都隨機。
- 表中是 2026-10-03 收窄[關節範圍](../../assets/robots/so_follower/docs/physical_model_zh_hant.md#關節範圍)之前的結果。收窄之後，自寫模擬每個 task 跑 20 回合：三個 Reach 和兩個 Tray 仍是 20/20，Stand 降到 15/20、RackOne 3/20、RackTwo 0/20，因為它們立牌時同時用到超過 ±85° 的 `elbow_flex` 和超過 ±150° 的 `wrist_roll`。同一天換成由網格算出的連桿慣量，並關閉 MuJoCo 的 midphase（繞過 Newton 的 BVH bug，見[紀錄](../../archive/v0/src/env/lightbox/notes/2026-10-03-gripper-inertia-and-midphase.md)）之後，三個 Reach 和兩個 Tray 仍是 20/20，Stand 12/20、RackOne 5/20、RackTwo 0/20。再把夾爪、托盤和牌架的摩擦改成 PLA 文獻值（靜 0.25、動 0.2）之後，三個 Reach 和兩個 Tray 仍是 20/20，Stand 15/20、RackOne 3/20、RackTwo 0/20。接著修改立牌動作讓它留在收窄後的範圍內（放開牌後不再往手臂方向退出、先轉到零點姿勢再回預備姿勢，見[把牌立起來](../../archive/v0/assets/scenes/lightbox/docs/scripted_policies_zh_hant.md#把牌立起來)），2026-10-03 所有 task（含擱置的 Pick、Sequence）在 seed 0 都是 20/20；seed 1 每個 task 跑 30 回合，除了 RackTwo 29/30（牌架旁的一張牌兩次沒夾到），其餘都是 30/30。
- Isaac Lab 開 4 個平行環境、每個環境跑 1 回合，所以是 4 回合。MuJoCo-Warp 每個 task 的 4 回合都以同樣方式失敗：夾爪一碰到靜置在托盤或墊子上的牌，MuJoCo-Warp 就讓牌往下穿過去；多跑也不會改變結論。追查過程見[紀錄](../../archive/v0/src/env/lightbox/notes/2026-10-01-sts3215-and-mjwarp.md)。
- Reach task 不碰牌，所以 MuJoCo-Warp 讓牌往下穿的問題不會發生。夾爪停的位置離目標牌中心：自寫模擬最多 1.3 mm，MuJoCo-Warp 0.9 到 1.7 mm，PhysX 0.1 mm 以內。Reach task 的 PhysX 用 `lab.sh run`（headless）執行。
- PhysX 於 2026-10-02 用上面的 `lab.sh gui` 指令執行。Stand 的 4 回合牌面朝向都偏了 -6.3° 到 -6.9°，在 `tile_standing()` 容許的 20° 以內。原因是牌放開後以底邊為支點倒回直立時，PhysX 讓它繞垂直軸轉了約 6°，見[紀錄](../../archive/v0/src/env/lightbox/notes/2026-10-01-isaaclab-bringup.md) 3.12；RackOne、RackTwo 的牌面朝向誤差都在 3° 以內。

各 task 的一個回合，左邊是自寫模擬的 viser viewer，右邊是 Isaac Lab PhysX 的 Kit viewport（RTX 渲染）。兩邊用同一個相機位置，都轉成 560×316、10 fps 的 animated WebP，並以模擬時間計算加速倍率：TrayRound、TrayRect 為 1.75 倍，Stand 為 5 倍，RackOne 為 6 倍，RackTwo 為 10 倍。兩邊的牌位置各自隨機，不是同一個回合。

| Task        | 自寫模擬（Newton + MuJoCo C）                                                      | Isaac Lab（PhysX，RTX）                                                                  |
| ----------- | ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| ReachSingle | ![ReachSingle：停在單獨的二筒上方](../../assets/media/mahjong_reach_single.webp)   | ![ReachSingle：停在單獨的二筒上方](../../assets/media/mahjong_reach_single_isaac.webp)   |
| ReachFixed  | ![ReachFixed：七張牌中停在二筒上方](../../assets/media/mahjong_reach_fixed.webp)   | ![ReachFixed：七張牌中停在二筒上方](../../assets/media/mahjong_reach_fixed_isaac.webp)   |
| ReachRandom | ![ReachRandom：七張牌中停在二萬上方](../../assets/media/mahjong_reach_random.webp) | ![ReachRandom：七張牌中停在二萬上方](../../assets/media/mahjong_reach_random_isaac.webp) |
| TrayRound   | ![TrayRound：紅中放進圓形托盤](../../assets/media/mahjong_tray_round.webp)         | ![TrayRound：紅中放進圓形托盤](../../assets/media/mahjong_tray_round_isaac.webp)         |
| TrayRect    | ![TrayRect：紅中轉正放進牌形托盤](../../assets/media/mahjong_tray_rect.webp)       | ![TrayRect：紅中轉正放進牌形托盤](../../assets/media/mahjong_tray_rect_isaac.webp)       |
| Stand       | ![Stand：紅中立起來](../../assets/media/mahjong_stand.webp)                        | ![Stand：紅中立起來](../../assets/media/mahjong_stand_isaac.webp)                        |
| RackOne     | ![RackOne：紅中立進牌架](../../assets/media/mahjong_rack_one.webp)                 | ![RackOne：紅中立進牌架](../../assets/media/mahjong_rack_one_isaac.webp)                 |
| RackTwo     | ![RackTwo：紅中、青發依序立進牌架](../../assets/media/mahjong_rack_two.webp)       | ![RackTwo：紅中、青發依序立進牌架](../../assets/media/mahjong_rack_two_isaac.webp)       |

- 自寫模擬用 `archive/v0/scripts/media/record_newton_view.sh <dir> 5 <秒數> <policy>` 錄製，5 是 viewer 的「Isaac Lab」視角，與 Kit viewport 的 `KIT_EYE`、`KIT_LOOKAT` 和 60° 水平視角相同。viewer 在本機 CPU 上只跑到實際時間的一半左右，所以轉檔時依面板上的模擬時間換算加速倍率。
- Isaac Lab 用 `scripted --num_envs 1 --viz kit --viewport_video_dir <dir>` 錄製（Isaac Lab 的 `VideoRecorder`），影片本身就是模擬時間。
- 兩邊都用 `scripts/media/to_webp.py` 轉檔。
- Reach task 以模擬時間的 1 倍播放。ReachRandom 的兩段都選了目標是二萬的回合（seed 1 的第 9 回合和第 1 回合），擺法不同。自寫模擬那一欄的錄影，從 viewer 重置手臂的那一幀開始剪，到下一次重置之前結束。

#### Domain randomization（選用，Reach task）

`scripted.py` 的 `--randomize` 在錄資料時打開 domain randomization，預設關閉，只開放三個 Reach task。依 group 開，逗號分隔，例如 `--randomize camera,arm`，或 `--randomize all`。`record_dataset.py` 會把它原樣轉給 `scripted.py`。取樣在 `archive/v0/src/env/lightbox/domain_randomization.py`，套用在 `scripted.py` 的 `randomize()`。

| Group    | 改什麼                                                               | 範圍                                                                           | 來源                                                                                      |
| -------- | -------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------- |
| `camera` | `side_cam` 的位姿，每個環境各抽一次                                  | 位置沿燈箱的 x、y ±2 cm、z ±1 cm；繞相機自身的軸 roll、pitch、yaw 各 ±0.05 rad | 場景 USD 的 `position_jitter_m`、`rotation_jitter_rad`，即 NVIDIA workshop 外部相機的範圍 |
| `light`  | 燈管的曝光與色溫（每個環境各抽），室內光的照度與色溫（全部環境共用） | 燈管 −1 到 +0.5 EV、5000 到 6500 K；室內 300 到 1000 lux、2700 到 6500 K       | 燈管是自訂、未實測；室內光是場景 USD 的 `room_light` 範圍                                 |
| `arm`    | 手臂的起始姿勢                                                       | 五個手臂關節各在零點 ±5° 內，夾爪不變                                          | 自訂                                                                                      |

- **單張與多張用同一組設定**。單張（ReachSingle）主要考定位，`camera`、`arm` 就夠了；多張（ReachFixed、ReachRandom）要讀牌面，牌面的明暗與色彩會隨光源改變，建議三組全開。
- **每個 group 有自己的亂數流** `(seed, 2, group)`，和牌的擺法、DART 雜訊 `(seed, 1)` 分開。同一個 seed，不論開不開 DR、開哪幾組，牌的擺法和目標都相同；第 e 個環境抽到的值也不受環境總數影響。
- **紀錄**：`--hdf5_file` 每個回合有 `randomization`（欄位與寬度寫在 `env_args["randomization"]`），`--dataset_dir` 的 npz 有 `randomization_<名稱>`，`result.json` 逐環境列出。記的是實際套用的值。
- **`side_cam` 只往前或往側邊移**：場景的 C920 機身模型不會跟著相機動，而相機原點就在鏡片上；往後移超過約 0.5 mm 就會進到機身裡、整張畫面全黑。所以往後的分量會鏡射成往前。
- **`gripper_cam` 不隨機**：支架已依實拍畫面擬合（見 `assets/robots/so_follower`）。用 Isaac Lab 的 `set_world_poses` 移動掛在連桿上的相機，會不會跟著連桿走也還沒確認。
- **室內光全部環境共用**：DomeLight 是無限遠的光，會照到所有環境，沒辦法逐環境設定；每批（`record_dataset` 的一個 seed）抽一次。
- **`light` 只在 RTX 上有效**：本機 Newton（`physics=newton_mjwarp`）的 Warp ray tracer 不讀 UsdLux 燈光，而且 kit-less 時 USD stage 上只有 `env_0`，所以 `scripted.py` 會印出警告並略過 `light`，也不寫進紀錄。`light` 在 PhysX 加 RTX 上還沒跑過。
- **不在 DR 裡的**：牌的位置與 yaw 本來就隨機；伺服增益沒有隨機，因為 scripted policy 依標稱的伺服模型補償下垂，增益一變，示範裡的 action 就不再對應實際姿勢。感光雜訊、模糊、壓縮、色彩偏移，留給訓練時的 `--dataset.image_transforms.enable=true`（LeRobot 0.6.1 預設 brightness、contrast、saturation、hue ±0.05、sharpness、affine）；hue 不要開太大，紅中和青發靠顏色區分。

**指令**

```sh
# Local CPU image: camera and arm only (light is skipped on Newton)
docker run --rm -v "$PWD:/workspace" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/src -w /workspace isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.isaaclab.scripted \
  --task Mahjong-ReachRandom-SO101-v0 --num_envs 4 --device cpu --viz none \
  --dataset_dir outputs/dr_check --randomize camera,arm physics=newton_mjwarp

# Cloud GPU, PhysX and RTX: a dataset with every group
archive/cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
  --task Mahjong-ReachRandom-SO101-v0 --num_envs 20 --episodes 60 \
  --root dataset/mahjong_isaac/reach_random_dr --randomize all --no-hdf5_compression
```

2026-10-03 在本機 CPU image（`physics=newton_mjwarp`）上檢查過：

- ReachRandom 與 ReachFixed 各 4 個環境，開 `--randomize all` 時都 4/4 成功。
- 同一個 seed 開與不開 DR，第 0 幀牌的位姿相同（差 1e-9 m 量級），手臂起始角度的差與抽到的值相差 0.1° 以內（settle 時的下垂）。
- 修正機身問題後，seed 0 與 seed 1 各 8 個環境的 `side_cam` 都沒有黑畫面。
- `--hdf5_file` 的 ReachSingle 回合可以照常用 `isaaclab_to_lerobot` 轉成 LeRobot 資料集。

### 1.2 DART 雜訊（選用）

錄製時在手臂關節的目標上加時間相關的雜訊，讓手臂偏離 scripted policy 的軌跡，夾爪不加；資料集裡的 action 仍是 policy 原本的目標，等於示範了怎麼回到原本的軌跡（Laskey et al., "DART: Noise Injection for Robust Imitation Learning", CoRL 2017）。目前還沒用它錄過資料集，`--action_noise_std` 該設多少也還沒試。

**相關檔案**

- `archive/v0/src/env/lightbox/action_noise.py`：Ornstein-Uhlenbeck 雜訊。每一步各自抽樣的雜訊幾乎會被位置控制的關節濾掉，所以用會持續漂移一段時間的雜訊。
- `archive/v0/src/env/lightbox/isaaclab/scripted.py`：`--action_noise_std`（每個手臂關節幾弧度，預設 0 表示不加）、`--action_noise_tau`（相關時間，預設 0.5 秒）。雜訊有自己的亂數流，同一個 seed 加不加雜訊，牌的位置都一樣。
- `src/data/isaaclab_to_lerobot.py`：HDF5 有 `intended_actions` 時拿它當 action，不用實際送出的目標。

**指令**

`record_dataset.py` 不認得的參數會轉交給 `scripted.py`，所以直接加在錄製指令後面：

```sh
archive/cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
  --task <id> --num_envs <環境數> --episodes 60 --root dataset/mahjong_isaac/<名稱> \
  --no-hdf5_compression --action_noise_std <弧度> --action_noise_tau 0.5
```

### 1.3 錄製 HDF5

`record_dataset.py` 一批一批跑 `scripted.py --hdf5_file`，每批換一個 seed。每批用 Isaac Lab 的 recorder（`ActionStateRecorderManagerCfg`）錄成 HDF5，成功與失敗的回合分成兩個檔案，再交給[轉換](#14-轉換)；轉換與下一批錄製同時進行，轉完就刪掉 HDF5。成功回合數達到 `--episodes` 或跑滿 `--max_batches` 批時停止。

**相關檔案**

- `archive/v0/src/env/lightbox/isaaclab/record_dataset.py`：分批錄製並呼叫轉換。`--example_hdf5` 另外保留 1 個成功回合的 HDF5（Isaac Lab 格式，gzip）當範例。
- `archive/v0/src/env/lightbox/isaaclab/scripted.py`：`--hdf5_file` 錄 HDF5；`--no-hdf5_compression` 不壓縮。

**指令**

於 2026-10-02 在 SkyPilot 租的 RunPod A40（48 GB VRAM、7.65 核 CPU）上，各 task 錄 60 個成功回合：

```sh
archive/cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
  --task <id> --num_envs <環境數> --episodes 60 --root dataset/mahjong_isaac/<名稱> \
  --example_hdf5 dataset/mahjong_isaac/examples/<名稱>.hdf5 --no-hdf5_compression
```

| Task      | 環境數 | 批次 | 成功 / 錄製回合 | 總耗時   | 每批原始 HDF5         | LeRobot 資料集               | HDF5 範例 |
| --------- | ------ | ---- | --------------- | -------- | --------------------- | ---------------------------- | --------- |
| TrayRound | 20、10 | 4    | 70/70           | 30.7 分  | 約 22 GB（20 個環境） | 120 MB（60 回合、14,672 幀） | 224 MB    |
| TrayRect  | 20、10 | 4    | 70/70           | 30.4 分  | 約 22 GB（20 個環境） | 117 MB（60 回合、14,672 幀） | 223 MB    |
| Stand     | 8      | 8    | 64/64           | 68.4 分  | 約 19 GB              | 212 MB（60 回合、28,038 幀） | 375 MB    |
| RackOne   | 5      | 13   | 62/65           | 109.9 分 | 約 11 到 17 GB        | 358 MB（60 回合、42,846 幀） | 508 MB    |

- 總耗時是 `record_dataset.py` 從第一批開始到最後一批轉完的時間，不含開機與下載。20 個環境的一批約 7.5 分鐘：模擬約 390 秒，匯出約 25 秒，Kit 啟動約 25 秒。Stand、RackOne 每批約 7 到 9 分鐘。
- TrayRound、TrayRect 原本以 50 回合為目標，錄了 3 批、每批 20 個環境，第 3 批多出的 10 個成功回合沒有轉進資料集；目標改成 60 回合後，再用 seed 3 補錄一批 10 個環境。成功數超過 60 的回合（Stand 4 個、RackOne 2 個）也沒有轉進資料集。
- RackOne 的 3 個失敗回合不在資料集裡；失敗原因沒有追查。
- RackTwo 這次沒有錄：它的回合最長，每個環境佔的 GPU 記憶體最多，只能開 3 個環境左右，估計要 4 小時以上。
- pod 從開機（含試跑）到刪除約 5 小時，A40 每小時 0.49 美元，合計約 2.5 美元。
- 環境數由 GPU 記憶體決定。recorder 把每一步的影像留在 GPU 上直到回合結束，每個環境每模擬 1 秒約多佔 0.125 GB；TrayRound 開 20 個環境時峰值 35.3 GB，GPU 使用率已達 97%，再多開也快不了多少。
- 每個環境每模擬 1 秒要花的實際時間：2 個環境 5.3 秒、4 個環境 3.3 秒、20 個環境 2.1 秒。
- 原始 HDF5 不壓縮（`--no-hdf5_compression`）：Isaac Lab 預設的 gzip 只用一個核心，約 70 MB/s，20 回合要 4 分鐘以上；不壓縮只要約 25 秒，檔案大約 5 倍，但轉完就刪。範例檔另外用 gzip 存。

### 1.4 轉換

把 HDF5 的回合接到 LeRobot 資料集。HDF5 存的是每個 60 Hz 控制步，轉換時只取 policy 還在動作時、每隔一步的那幀，得到 30 fps；action 優先用 `intended_actions`（見[DART 雜訊](#12-dart-雜訊選用)）。`--root` 已經有資料集時會接在後面，所以可以一批一批加。LeRobot 裝不進 Isaac Lab 的 uv 專案，所以在 repository 的 uv 專案執行。

**相關檔案**

- `src/data/isaaclab_to_lerobot.py`：HDF5 轉 LeRobot 資料集；`--include-failed` 連失敗的回合一起轉，`--max-episodes` 在資料集達到該回合數時停止。
- `src/data/sim_to_lerobot.py`：資料集的 features 與單位換算（`to_lerobot_units()`），跟 SO-101 實機資料集一致。

**指令**

`record_dataset.py` 會自動呼叫轉換，平常不用自己跑。要手動轉換時，例如把範例 HDF5 轉成只有 1 個回合的資料集：

```sh
PYTHONPATH=src uv run python -m data.isaaclab_to_lerobot \
  dataset/mahjong_isaac/examples/tray_round.hdf5 \
  --repo-id local/tray_round_example --root dataset/tray_round_example
```

### 1.5 LeRobot 資料集

LeRobot v3 格式，30 fps，存在 `dataset/mahjong_isaac/<名稱>/`（`dataset/` 不進 git）。各 task 的大小見[錄製 HDF5](#13-錄製-hdf5)。

| Feature                          | 形狀          | 內容                          |
| -------------------------------- | ------------- | ----------------------------- |
| `observation.state`              | 6             | 關節位置，度數，夾爪 0 到 100 |
| `action`                         | 6             | 關節目標，單位同上            |
| `observation.images.side_cam`    | 480 × 640 × 3 | 模擬燈箱裡的 C920，影片       |
| `observation.images.gripper_cam` | 480 × 640 × 3 | 夾爪上的相機，影片            |

**相關檔案**

- `dataset/mahjong_isaac/tray_round/`、`tray_rect/`、`stand/`、`rack_one/`：各 task 60 回合。
- `dataset/mahjong_isaac/examples/<名稱>.hdf5`：各 task 1 個回合的原始 HDF5。
- `dataset/mahjong_isaac/reach_random_1k/`：ReachRandom 1,000 回合、77,707 幀，每回合一種新擺法、隨機指定目標，無 DR。用兩台 RTX 4090 平行錄製（seed 100 起與 seed 200 起各 500 回合，`reach_random_1k_a`、`_b`），避開評估用的 seed 1000 起；1,000 回合的懸停姿勢兩兩不同。在本機用 `lerobot-edit-dataset` 合併後，上傳到 HF Hub 的私有資料集 [tc-huang/mahjong_reach_random_1k](https://huggingface.co/datasets/tc-huang/mahjong_reach_random_1k)，授權 CC BY-SA 4.0（畫面裡有牌面圖案，見 `assets/objects/mahjong/ARTWORK_NOTICE.md`），卡片附原作者標示。2026-10-04 錄製共約 2.7 小時、約 $2.7，包含驅動太舊而換掉的主機，以及一台慢了 5 倍以上、中途換掉的 RTX 4090。

**指令**

資料集錄在 pod 上，`dataset/` 被 git 忽略，要自己拉回本機：

```sh
archive/cloud/skypilot/isaaclab/lab.sh pull dataset/mahjong_isaac/<名稱> dataset/mahjong_isaac/<名稱>
```

用 Rerun viewer 預覽一個回合的兩台相機畫面，以及關節狀態與 action 隨時間的變化。在 macOS 上 torchcodec 找不到它支援的 FFmpeg，會先印出一段 traceback，LeRobot 再改用 PyAV，畫面照樣讀得到。

```sh
uv run lerobot-dataset-viz --repo-id local/tray_round \
  --root dataset/mahjong_isaac/tray_round --episode-index 0
```

上傳到 HF Hub：`src/data/push_to_hub.py` 會把授權設成 CC BY-SA 4.0，並在卡片寫入牌面圖案的原作者標示。token 讀 `HF_TOKEN` 或本機登入；在 pod 上錄完直接上傳的話，把 `HF_TOKEN` 放進 `.env`（`lab.sh` 會當成 secret 傳過去），再給 `record_dataset` 加 `--push_to_hub <repo> --hub_private --hub_description_file <檔案>`。token 會以明文留在 pod 上，建議用只能寫自己 repo 的 fine-grained token。

```sh
uv run python src/data/push_to_hub.py dataset/mahjong_isaac/<名稱> tc-huang/<repo> \
  --private --description_file <說明.md>
```

## 2. 訓練

把資料集上傳到另一個 SkyPilot 叢集訓練 policy，再把 checkpoint 下載回本機。

### 2.1 訓練 ACT

用 TrayRound 資料集訓練 ACT，於 2026-10-02 透過 SkyPilot 在 RunPod RTX PRO 4500 Blackwell（32 GB VRAM）上執行。沿用 `scripts/train_lerobot.sh` 的 ACT preset（ResNet-18 backbone、100 步 chunk、batch 8），但只跑 50,000 步。

**相關檔案**

- `cloud/jobs/train_act.yaml`：SkyPilot task。`DATASET` 是 `dataset/` 下的目錄，`TRAIN_ARGS` 傳額外的 `lerobot-train` 參數；資料集被 git 忽略，所以用 `file_mounts` 上傳。
- `scripts/train_lerobot.sh`：ACT 與 PI0 的 preset。

**指令**

```sh
sky launch -c act-mahjong --secret WANDB_API_KEY \
  --env DATASET=mahjong_isaac/tray_round --env TRAIN_ARGS="--steps=50000" \
  -i 30 --down cloud/jobs/train_act.yaml
```

| Task      | Policy | Batch | 步數   | Epoch | 速度                          | 訓練時間 | 叢集時間 | 費用     | 最終 loss              |
| --------- | ------ | ----- | ------ | ----- | ----------------------------- | -------- | -------- | -------- | ---------------------- |
| TrayRound | ACT    | 8     | 50,000 | 32.6  | 11.4 step/s（每秒 91 個樣本） | 73.0 分  | 81.5 分  | 約 $0.98 | 0.044（L1 loss 0.042） |

- 訓練時間從第一步算到最後一個 checkpoint。叢集時間另外加上訓練前約 5.5 分鐘（開機、同步 workdir 與資料集、`uv sync`）和訓練後約 3 分鐘（上傳 wandb、下載、關機）。費用以叢集時間乘上 RunPod 每小時 $0.72 計算。
- 瓶頸在 GPU：每步更新 0.085 秒、讀資料 0.001 秒（8 個 worker，用 torchcodec 解 AV1 影片），GPU 使用率 90%，32 GB 只用了 3.7 GB。加大 `--batch_size` 應該能提高每秒樣本數，但 ACT 的 learning rate 是配 batch 8 設定的，還沒試過。
- loss 是訓練 loss；成功率見[評估結果](v0_eval_act_smolvla_zh_hant.md)。

### 2.2 Checkpoint

每 20,000 步和結束時各存一次，每個約 600 MB：`pretrained_model` 約 200 MB，是評估要用的部分；`training_state` 約 400 MB，用來接續訓練。這次的 wandb artifact 只有 `pretrained_model`；task 現在也會上傳 `training_state`。

**相關檔案**

- `outputs/lerobot/<job name>/checkpoints/<步數>/pretrained_model/`：policy 權重與設定（`config.json`）。
- `outputs/lerobot/<job name>/checkpoints/<步數>/training_state/`：optimizer 等訓練狀態。

**指令**

`-i 30` 讓訓練叢集閒置 30 分鐘才關（預設 5 分鐘），有時間在關機前下載最後一個 checkpoint（這次花了 1 分 49 秒）：

```sh
rsync -a act-mahjong:sky_workdir/outputs/lerobot/<job name>/checkpoints/050000 \
  outputs/lerobot/<job name>/checkpoints/
sky down act-mahjong
```

### 2.3 pi0.5 的完整流程

從訓練到評估，照抄就能跑。指令都在 repository 根目錄執行。事前準備：`.env` 裡要有 `HF_TOKEN`，它的帳號要接受過 `google/paligemma-3b-pt-224` 的授權、能寫入要上傳的 repo；W&B 用 `uv run wandb login` 登入過即可。設定的理由、速度與費用見[評估結果](v0_eval_reach_random_1k_zh_hant.md#2026-10-05pi05-跑-reachrandom1000-回合)。

**1. 訓練**（約 4.6 小時、約 $10）

```sh
archive/cloud/skypilot/launch.sh -c pi05-reach -i 10 --down cloud/jobs/train_pi05.yaml \
  --env HUB_REPO=tc-huang/pi05_mahjong_reach_random_1k
```

- `archive/cloud/skypilot/launch.sh` 只傳 task 要的 `HF_TOKEN` 與 `WANDB_API_KEY`，見 [skypilot](../../archive/cloud/skypilot/README_zh_hant.md)。
- 資料集由 pod 從 Hub 的 `DATASET_REPO`（預設 `tc-huang/mahjong_reach_random_1k`）下載，不從本機上傳：pod 上 0.9 GB 只要約 16 秒，從家用網路上傳到歐洲的 pod 則要 45 分鐘以上。只在本機的資料集先用 `src/data/push_to_hub.py` 推成私有 dataset。
- 指令會一直顯示 log；按 Ctrl+C 只停止顯示，訓練照跑。之後用 `sky logs pi05-reach` 再看，或打開 log 開頭印出的 W&B 連結。
- 每 4,000 步的 checkpoint 存好後就推到 Hub 的 `step-<步數>` branch，最後一個也放在 `main`。訓練結束、閒置 10 分鐘後叢集自動刪除。
- 改步數時，cosine 衰減的長度要一起改：`--env TRAIN_ARGS="--steps=20000 --policy.scheduler_decay_steps=20000"`。

**2. 評估**（約 45 分鐘、約 $0.6）

```sh
ACCEPT_EULA=Y UP_GPUS=RTX6000-Ada:1 archive/cloud/skypilot/isaaclab/lab.sh up
archive/v0/cloud/skypilot/isaaclab/lab.sh eval hf:tc-huang/pi05_mahjong_reach_random_1k@step-012000 \
  Mahjong-ReachRandom-SO101-v0 --num_envs 25 --n_episodes 50 --viz none \
  --eval_arg=--policy.n_action_steps=10 --eval_arg=--policy.compile_model=false
archive/cloud/skypilot/isaaclab/lab.sh down
```

- 2026-10-05 以前的 `serve.py` 在一次評估的第二批以後，會把牌放回場景的預設位置（排成一直線），那時要把 50 回合分成兩次、每次一批來跑；已修正，見[重新評估](v0_eval_reach_random_1k_zh_hant.md#重新評估每批都放在第一批)。

- `hf:<repo>@<branch>` 讓 pod 直接從 Hub 下載 checkpoint（16.6 GB 約 40 秒），不經過本機；本機從 Hub 下載同一份花了 3.5 小時。
- 結果拉回 `outputs/eval/<task>_<UTC 時間>/`，結束時印出成功率。
- 一定要指定 `UP_GPUS`：fp32 的 pi0.5 權重 16.6 GB，加上 25 個環境要 48 GB 的卡，而 `lab.yaml` 預設挑最便宜的，可能挑到 24 GB 的 RTX 3090。RTX 6000 Ada 沒有空機時，改試 `RTXA6000:1` 或 `L40S:1`；RunPod 的 A40 常遇到太舊的驅動。
- 評完立刻 `down`：`lab.yaml` 閒置 20 分鐘才會自動關機。
- 評估中途斷線時，job 仍在 pod 上跑；等它結束後用 `archive/cloud/skypilot/isaaclab/lab.sh pull outputs/eval/<dir> outputs/eval/<dir>` 拉回結果。

## 3. 模擬評估

把 checkpoint 送回 `isaaclab` 叢集，在錄資料用的同一個模擬（PhysX、RTX）裡評估成功率。

### 3.1 lerobot-eval

用 `archive/v0/cloud/skypilot/isaaclab/lab.sh eval` 在雲端 GPU 上以 PhysX 加 RTX 評估 checkpoint。`lerobot-eval` 在 repository 的 uv 專案執行，透過 WebSocket 驅動 Isaac Lab 裡的[任務 server](#32-任務-server)。結果見[評估結果](v0_eval_act_smolvla_zh_hant.md)。

**相關檔案**

- `archive/cloud/skypilot/isaaclab/lab.sh`：`eval` 子指令。
- `src/env/lerobot_plugin/`：註冊 `--env.type=mahjong`，在 server 的弧度和資料集的單位之間換算。
- `src/env/remote/client.py`：gymnasium `VectorEnv`，把 `reset`、`step` 等呼叫轉給 server。
- `src/models/dummy/`：不看 observation 的 policy（`--policy.type=dummy`），沒有 checkpoint 時用來測試環境與評估流程。

**指令**

先開好 `isaaclab` 叢集（見 [skypilot 的 Isaac Lab 叢集](../../archive/cloud/skypilot/README_zh_hant.md#isaac-lab-叢集)），再把下載回來的 checkpoint 交給 `eval`。路徑要相對於 repository 根目錄，指到含有 `config.json` 的 `pretrained_model`：

```sh
archive/v0/cloud/skypilot/isaaclab/lab.sh eval \
  outputs/lerobot/<job name>/checkpoints/050000/pretrained_model \
  Mahjong-TrayRound-SO101-v0 --num_envs 4 --n_episodes 50
```

`eval` 依序做三件事：

1. `lab.sh push` 把 checkpoint 同步到 pod 上的同一個路徑；checkpoint 被 git 忽略，`sky exec` 不會同步它。checkpoint 若在 Hugging Face Hub 上，改傳 `hf:<user>/<repo>@<branch>`，pod 會直接從 Hub 下載到 `outputs/hub/` 下，不經過本機；`.env` 的 `HF_TOKEN` 經 stdin 傳過去，用來讀私有 repo。大型 checkpoint（例如 16.6 GB 的 pi0.5）一定要這樣做，見 [2.3](#23-pi05-的完整流程)。
2. 在 pod 上執行 `env.lightbox.isaaclab.serve --lerobot_eval`：先在 repository 的 uv 專案啟動 `lerobot-eval`，再在 Isaac Lab 的 uv 專案啟動任務 server，兩邊透過 `ws://127.0.0.1:8765` 連線。`--eval.batch_size` 會自動設成 `--num_envs`；`lerobot-eval` 結束後 server 也跟著結束，並沿用它的 exit status。
3. `lab.sh pull` 把結果拉回本機，見[評估結果](v0_eval_act_smolvla_zh_hant.md)。

- 預設在 VNC 顯示器上開 Kit viewport，畫面跟著 `env_0`，用 `archive/cloud/skypilot/isaaclab/lab.sh vnc` 觀看，同時以模擬時間 30 fps 錄成 `viewport/` 下的片段。即使只有一個環境，模擬也只有真實時間的約七分之一，VNC 畫面不會流暢，要看流暢的畫面就看錄下來的片段。加 `--viz none` 改成 headless，約快 10 %。
- ACT 要加 temporal ensembling：`--eval_arg=--policy.n_action_steps=1 --eval_arg=--policy.temporal_ensemble_coeff=0.01`。ACT 預設一次規劃 100 步（3.3 秒），中間不看畫面，抓不準牌。
- 環境數 25 最快：渲染每幀約有 160 ms 的固定成本，環境多才攤得掉；但傳輸和 client 的時間隨環境數線性增加，50 個反而比 25 個慢。各階段的時間見 [archive/v0/src/env/lightbox](../../archive/v0/src/env/lightbox/README_zh_hant.md#雲端-gpu)。
- `serve.py` 的參數：`--num_envs`（預設 2）、`--n_episodes`（預設 50）。其他 `lerobot-eval` 參數用 `--eval_arg` 一個一個傳，例如 `--eval_arg=--seed=0`。

在本機要分兩個終端機自己啟動。先照[任務 server](#32-任務-server) 開 server，等它印出 "listening" 之後再執行 `lerobot-eval`；`--eval.batch_size` 要等於 server 的 `--num_envs`：

```sh
PYTHONPATH=src uv run lerobot-eval --policy.path=<pretrained_model> \
  --env.discover_packages_path=env.lerobot_plugin --env.type=mahjong \
  --env.task=Mahjong-TrayRect-SO101-v0 \
  --eval.batch_size=2 --eval.n_episodes=10 --output_dir=outputs/eval/tray_rect

# Without a checkpoint: random actions in [-5, 5], in the dataset's units
PYTHONPATH=src uv run lerobot-eval \
  --policy.discover_packages_path=models.dummy --policy.type=dummy \
  --policy.mode=random --policy.low=[-5] --policy.high=[5] \
  --env.discover_packages_path=env.lerobot_plugin --env.type=mahjong \
  --env.task=Mahjong-TrayRect-SO101-v0 \
  --eval.batch_size=2 --eval.n_episodes=2
```

### 3.2 任務 server

把 Isaac Lab 的任務包成 WebSocket server，給 `lerobot-eval` 驅動。每則訊息是一個 safetensors blob 加上 JSON header，不用 pickle，兩邊不必安裝對方的套件。server 在 client 之間保持模擬執行，`lerobot-eval` 再跑一次不必重開 Isaac Lab。

- **步**：client 的一步是 30 fps 的一幀，和資料集一致；action 是絕對關節目標（弧度），維持兩個 60 Hz 控制步。
- **Observation**：關節位置（弧度），以及 640 × 480 的 `side_cam`、`gripper_cam` RGB 畫面。
- **Reset**：照 `scripted.py` 的方式擺牌，每個環境用 client 傳來的 seed 各建一個亂數產生器，再讓牌靜置。
- **回合**：任務的成功判定通過時結束並回報 `is_success`，否則到任務的時間上限結束。牌還在夾爪裡時成功判定也可能通過（見 `terminations.py`），所以回合可能在夾爪放開前就結束。

**相關檔案**

- `archive/v0/src/env/lightbox/isaaclab/serve.py`：任務 server；`--lerobot_eval` 讓它自己啟動 `lerobot-eval`；`reset(options={"layout_seed": s})` 照錄製時的方式擺牌。
- `archive/v0/src/env/lightbox/replay.py`：透過 server 回放資料集的 action，檢查評估環境是否跟錄製一致。
- `src/env/remote/server.py`：WebSocket server，只開放環境的 spaces、`reset`、`step` 和指定的 `call`、`get_attr` 名稱。
- `src/env/remote/protocol.py`：兩邊共用的訊息格式。

**指令**

雲端由 `lab.sh eval` 啟動，見 [lerobot-eval](#31-lerobot-eval)。在本機 CPU image 上，相機改用 Newton 的 Warp ray tracer 渲染，因為 RTX 需要 Kit：

```sh
docker run --rm -p 127.0.0.1:8765:8765 --cpus 4 --memory 8g \
  -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/src -w /workspace isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.isaaclab.serve \
  --task Mahjong-TrayRect-SO101-v0 --num_envs 2 --host 0.0.0.0 \
  --device cpu physics=newton_mjwarp
```

> [!WARNING]
> 本機只能驗證流程，不能評估 policy。Newton 的 renderer 畫不出泡棉墊、`gripper_cam` 一片黑，和資料集裡的 RTX 畫面不同；MuJoCo-Warp 上牌也會往下陷（見[紀錄](../../archive/v0/src/env/lightbox/notes/2026-10-01-sts3215-and-mjwarp.md)）。
