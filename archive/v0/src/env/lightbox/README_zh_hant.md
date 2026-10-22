# 燈箱環境（`src/env/lightbox/`）

[English](README.md) | 繁體中文

SO-101 麻將燈箱：手臂放在前方開口的燈箱裡，搭配泡棉墊、麻將牌、放置托盤和麻將牌架。場景本身和背後的設計考量見 [`assets/scenes/lightbox`](../../../assets/scenes/lightbox/README_zh_hant.md)；這個目錄放的是模擬它們的程式碼，分成兩個套件：

| 套件        | 執行環境                                               | 內容                                                                                                                                                                |
| ----------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `newton/`   | 直接用 Newton，不經過 Isaac Lab 或 Kit                 | 場景、相機和 viewer（`scene`）、scripted policy（`pick_place`、`stand_tile`、`hand`、`rack`）、錄製（`record_pick_place`、`record_rack`、`record_reach`、`record`） |
| `isaaclab/` | Isaac Lab，可用 Newton（本機 CPU）或 PhysX（雲端 GPU） | 下面的任務、它們的配置、成功判定和 IK model，以及 [Isaac Lab 模組](#isaac-lab-模組)                                                                                 |

`notes/` 記錄 Isaac Lab 任務的建置過程、遇到的問題與解法，以及待研究的題目：[`notes/2026-10-01-isaaclab-bringup.md`](notes/2026-10-01-isaaclab-bringup.md)。`Sim` 為什麼關閉 MuJoCo 的 midphase，以及背後的 Newton bug：[`notes/2026-10-03-gripper-inertia-and-midphase.md`](notes/2026-10-03-gripper-inertia-and-midphase.md)。

所有程式都在 Isaac Lab 的 uv 專案（Python 3.12）裡，從 repository 根目錄以模組方式執行，並設定 `PYTHONPATH=src`，例如 `python -m env.lightbox.newton.rack --headless`。`scripts/newton/newton_view.sh`、`scripts/newton/record_pick_place.sh`、`scripts/newton/record_reach.sh` 和 `cloud/skypilot/isaaclab/lab.sh` 都已經設定好。

> [!NOTE]
> 2026-10-03 在本機 CPU image 確認：使用 12 V 伺服參數、由 `ServoFeedforward` 補償手臂下垂（見 `assets/robots/so_follower` 的[影響](../../../../../assets/robots/so_follower/docs/physical_model_zh_hant.md#影響)一節）時，`env.lightbox.newton.scene --headless` 和 `env.lightbox.isaaclab.smoke`（`physics=newton_mjwarp`）都通過，Newton 的每個 scripted policy（含擱置的 task）在 seed 0 都是 20 回合成功 20 回合。

## Newton 模組

| 模組                                                                                                           | 用途                                                               |
| -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `env.lightbox.newton.scene`                                                                                    | viewer；`--headless` 檢查物理、兩台相機和 `tile_seated()`          |
| `env.lightbox.newton.pick_place`                                                                               | 夾起一張牌，放進托盤                                               |
| `env.lightbox.newton.stand_tile`                                                                               | 把一張牌以短邊立起來                                               |
| `env.lightbox.newton.hand`                                                                                     | 把兩張牌並排立起來，組成手牌                                       |
| `env.lightbox.newton.rack`                                                                                     | 把牌立進牌架；`--task rack_one`、`rack`、`pick` 或 `sequence`      |
| `env.lightbox.newton.record_pick_place`、`env.lightbox.newton.record_rack`、`env.lightbox.newton.record_reach` | 錄製 episode，給 `src/data/sim_to_lerobot.py` 轉成 LeRobot dataset |
| `env.lightbox.newton.record`                                                                                   | 錄製剛體姿勢，給 `scripts/replay/build_replay_stage.py` 重播       |

每個 policy 模組預設會開啟 viewer，加上 `--headless` 則改跑有成績的 episode；各 policy 的做法和結果見 [`assets/scenes/lightbox`](../../../assets/scenes/lightbox/README_zh_hant.md)。`scripts/newton/newton_view.sh <name>` 會啟動這些 viewer。

### 錄製 LeRobot dataset

`scripts/newton/record_pick_place.sh` 以 30 Hz 執行 scripted pick-and-place policy，把每個 episode 連同兩台相機的影像，以弧度為單位存成 `.npz` 放到 `dataset/sim_raw/pick_place`。接著 `src/data/sim_to_lerobot.py` 在主機上把它們轉成本機的 LeRobot dataset，放在 `dataset/so101_pick_place_sim`，並換成 SO-101 follower 的單位：手臂用度，gripper 用 0 到 100。`dataset/` 列在 gitignore 裡，不會推到 Hub。

```
for s in 0 1 2 3 4; do
  scripts/newton/record_pick_place.sh --episodes 10 --seed "$s" &
done; wait
uv run python src/data/sim_to_lerobot.py
```

在[實測吞吐量](../../../../../../docker/isaaclab-newton-cpu/README_zh_hant.md#實測吞吐量)那台主機上，這 50 個 episode 錄了 1136 秒（五個 container 平行執行，每個 episode 94 到 175 秒），轉換花了 180 秒。每個 container 分到兩個核心，但只用了大約一個（`docker stats` 約 104%），因為相機的 ray tracing 不會分散到多個核心。改用十個 container、每個用 `--cpus 1` 取代 script 的 `--cpus 2` 並給不同的 `--seed`，錄同樣 50 個 episode 應該能快將近一倍，約 10 分鐘；這點尚未測試。

## Isaac Lab 任務

由易到難排列。

| Task id                        | 場景                            | 內容                             | 時限 |
| ------------------------------ | ------------------------------- | -------------------------------- | ---- |
| `Mahjong-ReachSingle-SO101-v0` | `scene_reach_single.usda`       | 夾爪閉合，停在單獨的二筒上方     | 15 s |
| `Mahjong-ReachFixed-SO101-v0`  | `scene_reach.usda`              | 七張牌中停在二筒上方             | 15 s |
| `Mahjong-ReachRandom-SO101-v0` | `scene_reach.usda`              | 七張牌中停在指令指定的牌上方     | 15 s |
| `Mahjong-TrayRound-SO101-v0`   | `scene.usda`，托盤 `round_5mm`  | 紅中放進圓形托盤的凹槽，yaw 不限 | 20 s |
| `Mahjong-TrayRect-SO101-v0`    | `scene.usda`，托盤 `rect_5x3mm` | 紅中轉到對齊後放進牌形托盤的凹槽 | 20 s |
| `Mahjong-Stand-SO101-v0`       | `scene_stand.usda`              | 紅中立起來，字面朝向手臂         | 30 s |
| `Mahjong-RackOne-SO101-v0`     | `scene_rack_one.usda`           | 紅中立進架子，靠著端擋           | 50 s |
| `Mahjong-RackTwo-SO101-v0`     | `scene_rack.usda`               | 紅中、青發依序立進架子           | 90 s |

暫時擱置、放在 `isaaclab/shelved/` 的任務；這兩個需要辨識牌面：

| Task id                     | 場景                  | 內容                         | 時限  |
| --------------------------- | --------------------- | ---------------------------- | ----- |
| `Mahjong-Pick-SO101-v0`     | `scene_pick.usda`     | 五張牌中只把二萬放進架子     | 60 s  |
| `Mahjong-Sequence-SO101-v0` | `scene_sequence.usda` | 一萬、二萬、三萬依序排進架子 | 130 s |

- import `env.lightbox.isaaclab` 時就會註冊上面的任務；import `env.lightbox.isaaclab.shelved` 會連擱置的任務一起註冊。
- 時間到，或任務的成功判定通過時，回合就結束。`terminations.py` 是把 Newton 範例的判定（`tile_reached()`、`tile_seated()`、`tile_standing()`、`tiles_in_rack()`）改寫成 torch 的批次版本。目前還沒有 reward；reset 會把牌和托盤放回場景原本的位置。
- 托盤任務把托盤 spawn 成 kinematic rigid body（`lab/tray_<variant>.usda`），runner 可以每回合移動它。
- 資產和配置由 `scripts/lightbox/build_lightbox.py` 產生到 `assets/scenes/lightbox/lab/`（`build_lab()`），不要手改。
- Action 是 6 個關節的絕對位置目標，順序是 `shoulder_pan` 到 `gripper`；控制 60 Hz、物理 240 Hz，和 `newton/` 的模組相同。

## 選項

所有 Isaac Lab 模組都用 Isaac Lab 自己的 CLI：

| 選項         | 值                                                                                                                                  |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| `physics=`   | `isaacsim_physx`（預設，需要 Isaac Sim）、`newton_mjwarp`（kitless，本機 CPU 也能跑）                                               |
| `--viz`      | `none`、`viser`（網頁，port 8080）、`kit`（Isaac Sim GUI，要有顯示器，雲端用 VNC）、`newton_gl`（要有顯示器）；可以用逗號同時開多個 |
| `--device`   | `cpu`、`cuda:0`；PhysX 在 16 個環境以內時，`cpu` 每步比 `cuda:0` 快 1.4 到 4 倍（notes 3.13）                                       |
| `--num_envs` | 平行環境數                                                                                                                          |

## Isaac Lab 模組

| 模組                                                                             | 用途                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `env.lightbox.isaaclab.smoke`                                                    | 手臂維持初始姿勢、牌自然靜置，檢查手臂漂移 < 2 mm、牌移動 < 1 mm；`--hold` 會持續播放給 viewer 看                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `env.lightbox.isaaclab.check_kinematics`                                         | 比對 Isaac Lab articulation 的 link 位姿和 policy 用的 IK model 的 FK                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `env.lightbox.isaaclab.scripted`                                                 | 在 Isaac Lab 裡跑任務對應的 Newton scripted policy（`pick_place`、`stand_tile` 或 `rack`），所有環境同步推進，關掉任務的 termination，最後用任務的成功判定判定成敗。`--video_dir` 會錄下 `side_cam` 和 `gripper_cam` 的 RTX 影片（notes 3.11）；`--dataset_dir` 邊錄邊寫磁碟，每個環境輸出一個給 `src/data/sim_to_lerobot.py` 轉成 LeRobot dataset 的 npz（notes 4.4、4.7），另外寫 `timing.json` 記錄各階段耗時；`--action_noise_std` 在手臂關節的目標上加時間相關的雜訊，用來蒐集 DART 式的示範，資料集裡的 action 仍是 policy 原本的目標；`--randomize` 為 Reach task 打開 domain randomization（`camera`、`light`、`arm` 或 `all`，見 [experiments/mahjong](../../../../../experiments/mahjong/v0_pipeline_zh_hant.md#domain-randomization選用reach-task)） |
| `env.lightbox.isaaclab.serve`                                                    | 透過 WebSocket 把任務提供給 LeRobot policy，給 `lerobot-eval --env.type=mahjong` 用；見[評估 LeRobot policy](#評估-lerobot-policy)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `env.lightbox.isaaclab.diag_drives`、`env.lightbox.isaaclab.diag_mass_and_drive` | 除錯用：查關節 drive、質量與質心、重力的影響                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |

## 評估 LeRobot policy

LeRobot 和 Isaac Lab 不能共用同一個 Python 環境（見[依賴衝突](../../../../../../README_zh_hant.md#lerobot-與-isaac-lab-的依賴衝突)），所以任務和 policy 分成兩個 process：

| Process                  | 執行環境              | 模組                                                     |
| ------------------------ | --------------------- | -------------------------------------------------------- |
| 任務（server）           | Isaac Lab 的 uv 專案  | `env.lightbox.isaaclab.serve`                            |
| `lerobot-eval` 與 policy | repository 的 uv 專案 | `env.lightbox.lerobot_plugin`，註冊 `--env.type=mahjong` |

兩邊透過 `src/env/remote/` 溝通：client 是一個 gymnasium `VectorEnv`，它的 `reset`、`step`、`call`、`get_attr` 經 WebSocket 轉給 server；每則訊息是一個 safetensors blob 加上 JSON header，不用 pickle。server 只回應它允許的名稱，而且在 client 之間保持模擬執行，`lerobot-eval` 再跑一次不必重開 Isaac Lab。

- **步**：client 的一步是 30 fps 的一幀，和資料集一致；action 是絕對關節目標，維持兩個 60 Hz 控制步。
- **Observation**：關節位置，以及 640 x 480 的 `side_cam`、`gripper_cam` RGB 畫面。server 用弧度；plugin 用 `src/data/sim_to_lerobot.py` 的 `to_lerobot_units()`、`from_lerobot_units()` 換成資料集的單位（度數、夾爪 0 到 100）再換回來。
- **Reset**：照 `scripted` 的方式擺牌，每個環境用 `lerobot-eval` 傳來的 seed 各建一個亂數產生器，再讓牌靜置。
- **回合**：任務的成功判定通過時結束並回報 `is_success`，否則到任務的時間上限結束。牌還在夾爪裡時成功判定也可能通過（見 `terminations.py`），所以回合可能在夾爪放開前就結束。
- `--eval.batch_size` 必須等於 server 的 `--num_envs`；plugin 會在 rollout 前檢查它、task id（`--env.task`）和相機的大小。

在本機 CPU image 上，相機改用 Newton 的 Warp ray tracer 渲染，因為 RTX 需要 Kit：

```sh
docker run --rm -p 127.0.0.1:8765:8765 --cpus 4 --memory 8g \
  -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/src -w /workspace isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.isaaclab.serve \
  --task Mahjong-TrayRect-SO101-v0 --num_envs 2 --host 0.0.0.0 \
  --device cpu physics=newton_mjwarp

# 在另一個終端機，等 server 印出 "listening" 之後：
PYTHONPATH=src uv run lerobot-eval --policy.path=<checkpoint> \
  --env.discover_packages_path=env.lightbox.lerobot_plugin --env.type=mahjong \
  --env.task=Mahjong-TrayRect-SO101-v0 \
  --eval.batch_size=2 --eval.n_episodes=10 --output_dir=outputs/eval/tray_rect
```

> [!WARNING]
> 本機只能驗證流程，不能評估 policy。Newton 的 renderer 畫不出泡棉墊、`gripper_cam` 一片黑，和資料集裡的 RTX 畫面不同；MuJoCo-Warp 上牌也會往下陷（見[紀錄](notes/2026-10-01-sts3215-and-mjwarp.md)）。要在雲端 GPU 用 PhysX 加 RTX 評估，見[下文](#雲端-gpu)。

2026-10-02 用一個未訓練的 ACT（features 和 stats 取自 `dataset/so101_pick_place_sim`）測試：`lerobot-eval` 跑 TrayRect、2 個環境，每回合 600 步，約每秒 3.4 步（[運算資源](../../../../../../README_zh_hant.md#運算資源)中的 Mac，Docker 給 4 個 CPU）。

### 雲端 GPU

`cloud/skypilot/isaaclab/lab.sh eval` 在 Isaac Lab 的 pod 上同時跑兩個 process。它把 checkpoint 複製到 pod 上的同一路徑，再執行 `serve --lerobot_eval`：在 Isaac Lab 啟動前，先在 repository 的 uv 專案裡開 `lerobot-eval`，只服務這一個 client，結束時沿用它的 exit status。跑完後拉回 `outputs/eval/<task>_<時間>/`：`eval_info.json`、lerobot-eval 錄的前 10 個回合影片，以及開 Kit 時錄下的 viewport 片段。

```sh
CLUSTER=isaaclab-eval ACCEPT_EULA=Y cloud/skypilot/isaaclab/lab.sh up
# 在 VNC 畫面看 env_0（另開終端機執行 lab.sh vnc），viewport 也會同時錄下來。
CLUSTER=isaaclab-eval cloud/skypilot/isaaclab/lab.sh eval \
  outputs/lerobot/<job name>/checkpoints/last/pretrained_model \
  Mahjong-TrayRound-SO101-v0 --num_envs 2 --n_episodes 2 \
  --eval_arg=--policy.n_action_steps=1 --eval_arg=--policy.temporal_ensemble_coeff=0.01
# 量成功率，headless：
CLUSTER=isaaclab-eval cloud/skypilot/isaaclab/lab.sh eval <pretrained_model> <task> \
  --viz none --num_envs 25 --n_episodes 50 --eval_arg=...
```

- checkpoint 路徑相對於 repository 根目錄。每個 `--eval_arg` 傳一個參數給 `lerobot-eval`，其餘參數給 `serve`。
- client 在連線前就失敗時（例如少了套件），server 一開始 listen 就會停下，job 不會一直等下去，`serve` 也以 client 的 exit status 結束（在 CPU image 上用一個以 exit 3 結束的假 `uv` 驗證過）。
- 開 Kit 時，`--viewport_video_dir`（`lab.sh eval` 會自動設定）以模擬時間 30 fps 錄下 viewport，存成 1280 × 720、每段 `--clip_seconds`（預設 20）秒的片段。不管模擬跑得多慢，片段播放起來都是真實速度。一段片段的畫面在寫檔前都留在記憶體，20 秒約 1.7 GB，寫檔時模擬會暫停；第一幀是黑的。

**速度**。server 每 100 步印出各階段每步的平均時間：`sim`（物理，開 Kit 時加上渲染）、`observe`（從 GPU 讀出畫面，headless 時加上渲染）、`outside`（編碼、WebSocket，以及 client 的影像處理和 policy）。`serve --lerobot_eval` 會傳 `--env.report_every=100`，讓 client 用同樣方式拆開 `outside`：`encode`、`round trip`（server 的一步、雙向傳輸和 server 的編碼）、`decode`、`other requests`（例如 `render`）和 `caller`（LeRobot 的處理與 policy）。一步是模擬時間 1/30 秒。2026-10-02 在 RunPod A40 上，ACT 加 temporal ensembling，取 100 步平均：

| `--viz` | 環境數 | sim    | observe | outside | 每步   | 每秒環境步數 |
| ------- | ------ | ------ | ------- | ------- | ------ | ------------ |
| kit     | 1      | 185 ms | 6 ms    | 45 ms   | 0.24 s | 4.2          |
| kit     | 25     | 767 ms | 46 ms   | 613 ms  | 1.43 s | 17.5         |
| none    | 25     | 86 ms  | 686 ms  | 505 ms  | 1.28 s | 19.5         |
| none    | 50     | 104 ms | 1493 ms | 1416 ms | 3.01 s | 16.6         |

- 渲染每幀約 160 ms，每多一個環境（兩台 640 × 480 的 RTX 相機，開 DLAA）再加約 25 ms。headless 時 Kit 在讀相機時才渲染，所以時間從 `sim` 移到 `observe`；viewport 本身約 40 ms。
- `outside` 每個環境約 20 ms，所以 50 個環境比 25 個慢。
- 即使只有一個環境，也只有真實時間的約七分之一，VNC 畫面不可能流暢；改看錄下來的片段。
- 在 RunPod L40S 上，也就是下面那輪完整的評估（Kit、25 個環境）：`sim` 約 330 ms、`observe` 約 55 ms，是 A40 的一半；`outside` 約 485 ms，所以每步約 0.87 秒（每秒 29 個環境步）。client 把 `outside` 拆成約 220 ms 的傳輸加 server 編碼（round trip 約 610 ms 減掉 server 的 390 ms），以及約 255 ms 的 `caller`：WebSocket 每步傳 46 MB 的畫面，約每秒 200 MB；policy 每步要在 Kit 渲染用的同一張 GPU 上，對 50 張畫面跑 ACT 的 ResNet。`lerobot-eval` 錄前 10 個回合的影片時，`render` 每步再多 80 到 180 ms，重傳 client 手上已經有的畫面。
- server 每個 client step 只渲染一次。Isaac Lab 不管有沒有相機要讀，每 `render_interval` 個 physics step 就渲染一次，而只有第二個 control step 的畫面會被觀測，所以 `render_once_a_frame()` 把它加倍。在這之前，10 個環境每步 1.0 秒。

**結果**。2026-10-02 用 `act_20261001_192334`（ACT，在 `dataset/mahjong_isaac/tray_round` 上訓練 50,000 步）跑 TrayRound，`lerobot-eval` 的 seed 從 1000 開始：

| Action chunk                                                              | GPU  | 回合          | 成功      |
| ------------------------------------------------------------------------- | ---- | ------------- | --------- |
| ACT 預設：一次規劃 100 步（3.3 秒）                                       | A40  | 10            | 0         |
| Temporal ensembling（`n_action_steps=1`、`temporal_ensemble_coeff=0.01`） | A40  | 35（10 + 25） | 4（11 %） |
| Temporal ensembling，完整一輪                                             | L40S | 50（25 + 25） | 5（10 %） |

- A40 的兩輪都在第一批結束後，為了改設定提前停掉。完整的一輪共 21 分鐘，跑 2 批、每批 600 步，其中 2.5 分鐘是 `lerobot-eval` 寫影片；成功的是第 3、13、37、42、45 回合，都不在 env_0，所以 viewport 片段裡只有失敗的回合。片段是固定的 20 秒，不是按回合切。
- policy 會移到牌旁邊，但抓得不準：夾爪壓在牌上，或把牌推開，然後停在那裡。在兩個訓練回合上做 open loop，它的 action 每個關節平均差 1.5 到 2 度（wrist roll 約 4 度），最多差 10 到 28 度。
- 從影片檢查的那一次成功，判定通過時牌已在托盤裡，但還夾在夾爪中（見 `terminations.py`）。

**回放檢查**。policy 不夠好，和評估環境跟錄製不一致，兩者失敗起來看不出差別。`env.lightbox.replay` 用來分辨：它從錄製時的擺放開始（`reset(options={"layout_seed": s})`，照 `scripted --seed s` 的方式擺），透過 server 以 30 fps 回放資料集自己的 action，跟 policy 的動作方式相同。2026-10-02 在 RunPod A40 上，checkpoint 訓練用的 50 個回合全部再次成功，代表評估環境和錄製一致，10 % 是 policy 本身的問題：

```sh
CLUSTER=isaaclab-replay ACCEPT_EULA=Y cloud/skypilot/isaaclab/lab.sh up
CLUSTER=isaaclab-replay cloud/skypilot/isaaclab/lab.sh push \
  dataset/mahjong_isaac/tray_round dataset/mahjong_isaac/tray_round
CLUSTER=isaaclab-replay cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.serve \
  --task Mahjong-TrayRound-SO101-v0 --num_envs 20 --once --viz none
# In another terminal, once it listens:
ssh isaaclab-replay 'cd ~/sky_workdir && PYTHONPATH=src ~/.local/bin/uv run \
  --frozen --no-dev python -m env.lightbox.replay \
  --root dataset/mahjong_isaac/tray_round --episodes 0-49 \
  --out outputs/replay/tray_round.json'
```

- 第一幀和錄製時的差異是 1.5 到 4.3（平均絕對差，0 到 255）。用錯 seed 擺放的回合約差 17；超過 10 時腳本會標示出來。
- 每次成功都在第 144 到 201 步，比錄製結束早 72 到 75 步：錄製在手臂退開時還在繼續。
- 關節跟著錄製的狀態，平均差 0.2 到 0.7 度（wrist roll 0.7，夾爪 0.1，以 0 到 100 計）。這一輪把每個回合結束的那一步也算進去，那時 Isaac Lab 已經把環境 reset，所以漂移被高估了；腳本現在會排除那一步。
- 資料集現在有 60 個回合：最後 10 個是 checkpoint 訓練完之後，用 seed 3、10 個環境補錄的。要單獨回放，加上 `--episodes 50-59 --first-episode 50 --first-seed 3 --per-seed 10`。

**還沒測的部分**：

- 其他任務或其他 checkpoint：只有 TrayRound 有 policy。
- 回放第 50 到 59 回合，以及排除 reset 那一步之後的關節漂移。
- 改用 shared memory 而非 WebSocket 傳畫面，在 L40S 上每步約 220 ms；`render` 改由 client 用上一次的觀測回答，不經 server。
- RTX 6000 Ada；更小的畫面（需要該尺寸的資料集和 policy），或與資料集不同的 RTX 設定。
- 留著 viewport 片段時主機的記憶體：完整一輪順利寫出 600 幀的片段，但沒有量峰值。

## 對照實機相機

以下三個工具把實體的 `side_cam`、`gripper_cam` 和模擬為它們渲染的畫面拿來對照。它們只做比對，不會修改相機或場景。

| 工具                               | 執行環境            | 用途                                                                         |
| ---------------------------------- | ------------------- | ---------------------------------------------------------------------------- |
| `scripts/real/calibrate_camera.py` | uv，依 PEP 723 標頭 | 在 640 × 480 下校正 webcam 的內參，依 OpenCV 的 Python 校正教學              |
| `scripts/real/compare_camera.py`   | uv，依 PEP 723 標頭 | 透過場景的鏡頭，把 webcam 即時畫面疊在資料集中同一台相機的畫面上             |
| `scripts/real/hold_pose.py`        | uv，依 PEP 723 標頭 | 讓實體 follower 停在資料集某一幀的關節狀態，補上伺服馬達的下垂，最後放回原位 |

**1. 內參，每台相機做一次。** 照 [experiments/mahjong 的「相機內參校正」](../../../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正)產生棋盤格，以 100 % 比例列印，固定在平整的板子上，再量一格的邊長。先設定好相機的對焦，因為內參只在量測時的對焦下成立；兩個 script 都不會設定對焦或曝光。

```sh
uv run scripts/real/calibrate_camera.py outputs/camera_calib/side_cam \
  --camera 0 --square-mm 20.0
```

畫面畫出棋盤角點時按 Space 存一張，共存 20 到 30 個視角：有近有遠，傾斜到約 45 度，棋盤要碰到畫面的每一邊和每個角落。按 `q` 會用存下的影像校正，印出每張的重投影誤差，並把 `intrinsics.json` 寫在影像旁邊。不加 `--camera` 時只重新校正，例如刪掉一張誤差大的影像之後。用已知針孔鏡頭（有雜訊、無畸變）渲染的 20 個視角測試時，焦距誤差在 0.2 % 以內，主點誤差在 0.5 px 以內。

**2. `side_cam`。** 把場景擺成和參考幀相同，再移動實體 C920，直到墊子、牌架和牆面對齊：

```sh
uv run scripts/real/compare_camera.py --camera 0 --key side_cam \
  --intrinsics outputs/camera_calib/side_cam/intrinsics.json \
  --dataset dataset/so101_sequence_isaac_rtx --episode 0 --frame 0
```

即時畫面會先透過場景中那台相機的鏡頭重新映射，鏡頭參數讀自 `assets/scenes/lightbox/scene.usda`。這樣實體鏡頭的畸變和焦距差異就消掉了，剩下的差異只來自相機的位姿。按鍵：`1` 混合，`2` 把模擬畫面的邊緣疊在即時畫面上，`3` 在兩者之間閃爍切換，`[` `]` 調整混合比例，`g` 格線，`s` 存到 `outputs/compare_camera/`。每個 episode 的牌位置都是隨機的，請以固定不動的物件對齊。

**3. `gripper_cam`。** 第 0 幀時腕部相機只看到夾爪和後牆，所以這一幀只檢查支架和鏡頭：手臂的姿勢不會讓夾爪在畫面中移動，只有夾爪的開合會。往下看墊子的畫面（例如 episode 0 的第 60 幀）則會檢查整條鏈，包括手臂的校正。先讓手臂處於可以回去的休息姿勢，在一個終端機讓手臂停在該幀的狀態，在另一個終端機比對：

```sh
uv run scripts/real/hold_pose.py \
  --port <port> --id <robot id> \
  --dataset dataset/so101_sequence_isaac_rtx --episode 0 --frame 60
uv run scripts/real/compare_camera.py --camera 1 --key gripper_cam \
  --intrinsics outputs/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
  --dataset dataset/so101_sequence_isaac_rtx --episode 0 --frame 60
```

`hold_pose` 以每秒 15 度移動目標，再依量到的誤差逐步修正每個目標（離狀態最多 5 度），直到每個關節的誤差都在 0.3 以內，然後印出剩下的誤差和用上的修正量。按 Enter 會讓手臂回到起始位置並釋放力矩。它還沒在實體手臂上跑過；測試是讓它控制一個模擬會下垂的 follower。

## 本機 CPU（Newton）

```sh
docker run --rm --cpus 4 --memory 8g -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/src -w /workspace isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.isaaclab.smoke --num_envs 4 --device cpu --viz none physics=newton_mjwarp
```

在瀏覽器看：加上 `-p 127.0.0.1:8080:8080`，並改用 `--viz viser --hold`，再打開 http://localhost:8080。

Image 由 `../docker/isaaclab-newton-cpu/Dockerfile` 產生，Isaac Lab 是 `develop` 的 `c9f9e22`。

## 雲端（SkyPilot，RunPod，Isaac Sim）

在 repo 根目錄執行；`.env` 裡要有 `SKYPILOT_DOCKER_PASSWORD`（GitHub classic PAT，只勾 `read:packages`）。`lab.sh` 會把參數交給 pod 上的 `python`，並把 `PYTHONPATH` 設為 `src/`。

```sh
ACCEPT_EULA=Y cloud/skypilot/isaaclab/lab.sh up          # 開機、安裝、跑 PhysX smoke test
cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.scripted --task Mahjong-RackTwo-SO101-v0 --num_envs 4 --viz none
cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.smoke --viz none physics=newton_mjwarp   # 同一台，改用 Newton
cloud/skypilot/isaaclab/lab.sh viser -m env.lightbox.isaaclab.smoke --num_envs 4 --hold             # 瀏覽器：http://localhost:8080
cloud/skypilot/isaaclab/lab.sh gui -m env.lightbox.isaaclab.smoke --num_envs 4 --viz kit --hold     # 在 VNC 顯示器上開 Isaac Sim GUI
cloud/skypilot/isaaclab/lab.sh vnc                                                                  # 用 TigerVNC 看
cloud/skypilot/isaaclab/lab.sh down
```

`up` 遇到主機本身的問題會關機、換一台重開，最多 `UP_TRIES` 次（預設 3）：沒有空機、驅動低於 `lab.yaml` 的 `MIN_DRIVER`（Isaac Lab 的 PyTorch 是 CUDA 13 版，需要 R580 以上）、主機沒提供 NVIDIA 圖形函式庫，超過 `UP_PULL_MINUTES`（預設 25）分鐘還在下載 image，或 smoke test 每步超過 `UP_MAX_SMOKE_MS`（預設 150）毫秒。最後一項是因為同型號的主機效能可能差很多：A40 是 29 到 40 ms、RTX 4090 是 24 ms，但有一台 RTX 4090 是 377 ms，錄製也慢了 5 倍以上。`UP_GPUS`（例如 `RTX4090:1`）可以指定 GPU，取代 `lab.yaml` 的選擇。SkyPilot 0.13 開 RunPod 時無法指定驅動或 CUDA 版本，2026-10-04 一次評估就遇到兩台 570 的主機與兩台下載超過 20 分鐘的主機。其他失敗不重試，叢集留著除錯。

### 錄 LeRobot dataset

```sh
cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.scripted --task Mahjong-Sequence-SO101-v0 \
  --num_envs 4 --viz none --dataset_dir dataset/isaac_raw/sequence      # PhysX + RTX 雙相機，30 fps
cloud/skypilot/isaaclab/lab.sh convert dataset/isaac_raw/sequence so101_sequence_isaac_rtx  # 在 pod 上轉換，拉回 dataset/
uv run lerobot-dataset-viz --repo-id local/so101_sequence_isaac_rtx \
  --root dataset/so101_sequence_isaac_rtx --episode-index 0             # 本機用 Rerun 看
```

- 原始 npz 每回合約 3.7 GB，只留在 pod 上；轉好的資料集 4 回合約 84 MB。
- `convert` 預設只收成功的回合，要包含失敗的回合就在最後加 `--include-failed`。
- 效率（A40，2026-10-01）：4 個環境約 21 回合 / 小時，16 個環境約 44 回合 / 小時（只算錄製）。RTX 相機讀回占大部分時間，詳見 notes 4.4 到 4.5；畫面真實感的檢查見 notes 4.6。
- `record_dataset` 錄 ReachRandom（回合短，約 90 步），20 個環境、每批 20 回合，A40（2026-10-03）與 RTX 4090（2026-10-04）實測：

  | 每批                  | A40                   | RTX 4090              |
  | --------------------- | --------------------- | --------------------- |
  | 模擬加渲染            | 約 110 秒             | 約 31 秒              |
  | Kit 啟動              | 約 30 秒              | 約 20 秒              |
  | 錄一批合計            | 約 195 秒             | 約 77 秒              |
  | 每小時回合數          | 約 370                | 約 935                |
  | 錄 1,000 回合（單台） | 約 2.7 小時、約 $1.33 | 約 1.1 小時、約 $0.79 |
  - 每批的原始 HDF5 約 8.6 GB。`record_dataset` 一批轉檔時錄下一批，轉完就刪，所以磁碟峰值約兩批，和總回合數無關。A40 上轉檔和錄製都約 195 秒；4090 上轉檔跟得上錄製。
  - 4090 上 20 個環境的顯存峰值：headless 約 16 GB，`--viz kit`（在 VNC 上看）約 17.9 GB，總共 24.5 GB。依此推估最多約 30 到 35 個環境，沒有實測；環境多可以攤掉每批約 45 秒的固定開銷，但轉檔可能跟不上。RunPod 目錄寫 4090 有 29 GB RAM，實際兩台 pod 的 cgroup 上限是 125 與 167 GB。
  - `--viz kit` 時，pod 第一次啟動 Kit 要編譯 shader，這次約 7 分鐘。

- `ACCEPT_EULA=Y` 代表接受 NVIDIA Isaac Sim 的授權條款。
- 主機的 driver 必須 ≥ 580.95.05（CUDA 13 的 PyTorch），太舊的話 setup 會立刻失敗，換一台再開。
- 閒置 20 分鐘會自動 `down`；VNC 或 Viser 的 SSH tunnel 開著時不算閒置。
- 只用 RunPod：SkyPilot 0.13 的 Vast 整合目前不能用（見 notes 5.2）。
