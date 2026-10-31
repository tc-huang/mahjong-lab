# 麻將任務

[English](README.md) | 繁體中文

v1 的任務：reach、托盤、立牌與牌架，內容以這個資料夾裡的程式碼為準。Isaac Lab 透過 `isaaclab.tasks` entry point 找到它們：import [`__init__.py`](__init__.py) 時，就會註冊下面所有的 task ID。各預設值的出處見[參數來源](../docs/design_zh_hant.md#參數來源)；scripted policy、錄製與驗收的過程見 [docs](../docs/)。

## Task ID

| 任務      | Task ID                                | 墊子上的牌數 | 牌面              |
| --------- | -------------------------------------- | ------------ | ----------------- |
| Reach     | `Mahjong-Reach7TwosFaces-SO101-v1`     | 7            | `twos`，每種 1 張 |
| Reach     | `Mahjong-Reach1RedFaces-SO101-v1`      | 1            | `red`             |
| 托盤      | `Mahjong-Tray7TwosFaces-SO101-v1`      | 7            | `twos`，每種 1 張 |
| 托盤      | `Mahjong-Tray1RedFaces-SO101-v1`       | 1            | `red`             |
| 立牌      | `Mahjong-Stand7TwosFaces-SO101-v1`     | 7            | `twos`，每種 1 張 |
| 立牌      | `Mahjong-Stand1RedFaces-SO101-v1`      | 1            | `red`             |
| StandRack | `Mahjong-StandRack7TwosFaces-SO101-v1` | 7            | `twos`，每種 1 張 |
| StandRack | `Mahjong-StandRack1RedFaces-SO101-v1`  | 1            | `red`             |
| Rack      | `Mahjong-Rack7TwosFaces-SO101-v1`      | 7            | `twos`，每種 1 張 |
| Rack      | `Mahjong-Rack1RedFaces-SO101-v1`       | 1            | `red`             |

在這些 task 上錄的資料集與訓練的模型，見 [experiments/mahjong](../../../experiments/mahjong/README_zh_hant.md#各-task-的資料集與模型)。

錄製新資料用的牌面集合，也就是 [`common/spec.py`](common/spec.py) 的 `FACE_SETS`：

| 集合   | 牌面                                     | 用途                                                 |
| ------ | ---------------------------------------- | ---------------------------------------------------- |
| `twos` | 二萬、二筒、二索、東風、紅中、青發、白板 | 三種數牌各取「二」，加上東風和三元牌                 |
| `red`  | 紅中                                     | 只有一張牌，讓 policy 學托盤任務的動作，不必分辨牌面 |

`twos` 的牌面，也就是牌上印的圖，取自 `assets/objects/mahjong/textures/`；`red` 是其中的紅中。牌面圖以 CC BY-SA 4.0 授權（[出處](../../../assets/objects/mahjong/ARTWORK_NOTICE.md)）。

| 二萬                                                                                        | 二筒                                                                                  | 二索                                                                                    | 東風                                                                                     | 紅中                                                                                      | 青發                                                                                        | 白板                                                                                        |
| ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| <img src="../../../assets/objects/mahjong/textures/characters_2.png" alt="二萬" width="56"> | <img src="../../../assets/objects/mahjong/textures/dots_2.png" alt="二筒" width="56"> | <img src="../../../assets/objects/mahjong/textures/bamboo_2.png" alt="二索" width="56"> | <img src="../../../assets/objects/mahjong/textures/wind_east.png" alt="東風" width="56"> | <img src="../../../assets/objects/mahjong/textures/dragon_red.png" alt="紅中" width="56"> | <img src="../../../assets/objects/mahjong/textures/dragon_green.png" alt="青發" width="56"> | <img src="../../../assets/objects/mahjong/textures/dragon_white.png" alt="白板" width="56"> |

## 各任務共通

| 項目     | 定義                                                                                                                                                                                                                                                                                                                                                                      |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 控制頻率 | 30 Hz（`CONTROL_HZ`）；每個控制步跑 `PHYSICS_HZ // CONTROL_HZ` 個物理步，`scene_cfg` 的 210 Hz 下是 7 個                                                                                                                                                                                                                                                                  |
| 動作     | 六個關節（`shoulder_pan` 到 `gripper`）的絕對關節位置目標，不縮放、不加預設偏移（`config/so101/joint_pos_env_cfg.py`）                                                                                                                                                                                                                                                    |
| 觀測     | `policy`：六個關節位置；`images`：`front_cam` 與 `gripper_cam` 的 RGB，不正規化，和 LeRobot 錄製的一樣；`task`：目標的牌面，也就是它在 `faces()` 裡的索引                                                                                                                                                                                                                 |
| 指令     | 每個環境一句，放在 `env.extras["instruction"]`，只有牌名會變；`env.extras["episode"]` 記錄每個環境的（seed、環境、回合）                                                                                                                                                                                                                                                  |
| Reward   | 沒有：這些任務是給模仿學習用的                                                                                                                                                                                                                                                                                                                                            |
| Reset    | 手臂回到預設姿勢；所有牌先停到墊子外，再把這個回合的牌擺上墊子（`lay_out`）；`start_offset_deg` 大於 0 時，每個關節從休息姿勢偏移最多這麼多度（`offset_start`）                                                                                                                                                                                                           |
| 隨機性   | 每個回合有自己的亂數序列 `episode_rng(seed, 環境, 回合)`，所以同一個 seed 不論由誰執行，擺法都一樣；手臂的起始姿勢另有自己的序列。托盤 task 的場景移動（`arm_pose_range`、`front_cam_jitter`、`tray_pose_range`）則用 torch 的全域亂數，由 Isaac Lab 以 env 的 seed 設定：只有 seed、環境數和 reset 順序都相同時才會重現，不能逐回合重現；每回合抽到的值記在 `plan/` 底下 |
| 擺牌     | 先決定目標：牌面在任務的牌面中均勻抽，再決定位置；干擾牌的牌面從其他牌面產生的牌中不放回地抽。每張牌都牌面朝上，位置在墊子上均勻分布、yaw 任意，四個角都要在墊子上、也在搆得到的範圍內（範圍見各任務）；牌可以互相碰到（`min_gap_m` 為 0）                                                                                                                                |
| 推動     | 牌面的任一個角離擺放時的位置超過 1 mm（`max_corner_shift_m`）就失敗；托盤與立牌任務不計目標本身，因為它會被拿起來                                                                                                                                                                                                                                                         |
| 逾時     | 回合到達時限時以 `time_out` 結束                                                                                                                                                                                                                                                                                                                                          |

## Reach

讓固定側夾爪的尖點停在指定的牌上方（[`reach/`](reach/)）。

<img src="../../../assets/media/mahjong_v1_reach07_twos.webp" alt="手臂停在七張牌中的東風上方，左為 front_cam，右為 gripper_cam" width="480">

`Mahjong-Reach7TwosFaces-SO101-v1` 的 scripted 示範，取自 `tc-huang-mahjong/mahjong_v1_reach07_twos_ovphysx_perturb_off5_mirabilis-mac` 的第 0 回合：左邊是 `front_cam`，右邊是 `gripper_cam`，實際速度播放。

| 設定             | 定義                                                            |
| ---------------- | --------------------------------------------------------------- |
| 指令             | `Point at the {name} tile.`，例如 `Point at the Two Dots tile.` |
| 時限             | 10 s                                                            |
| 場景             | 共用場景 `MahjongSceneCfg`，沒有托盤                            |
| 目標可以擺在哪裡 | 墊子上夾爪尖端搆得到的範圍（`reach.json`）                      |
| 牌周圍的保留空間 | 沒有：牌可以互相碰到                                            |
| 隨機化           | 手臂的起始姿勢（`start_offset_deg`），預設關閉                  |

| 判定         | 條件                                                                                     | 參數                 |
| ------------ | ---------------------------------------------------------------------------------------- | -------------------- |
| 在牌上方     | 尖點在牌面輪廓內，並沿著牌自己的 +z 方向位在牌面上方 -1 到 10 mm；下限允許尖點貼在牌面上 | `height_band_m`      |
| `success`    | 從 `judged_from` 起，連續 1 s（30 個控制步）在目標上方，且沒有任何失敗；不判斷關節轉速   | `dwell_s`            |
| `pushed`     | 任何一張牌（包括目標）的牌面角，離擺放時的位置超過 1 mm                                  | `max_corner_shift_m` |
| `wrong_tile` | 連續 1 s 在另一張牌上方                                                                  | `dwell_s`            |
| `time_out`   | 10 s 內以上都沒發生                                                                      | `episode_length_s`   |

`judged_from` 預設是回合的第一步；scripted policy 可以另外指定，讓停留時間在它的推動結束之後才開始累計。

## 托盤

把指定的牌從墊子上拿起來，放進托盤的凹槽（[`tray/`](tray/)）。

| `Mahjong-Tray1RedFaces-SO101-v1`                                                                                                  | `Mahjong-Tray7TwosFaces-SO101-v1`                                                                                                            |
| --------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| <img src="../../../assets/media/mahjong_v1_tray01_red.webp" alt="夾起紅中放進托盤，左為 front_cam，右為 gripper_cam" width="480"> | <img src="../../../assets/media/mahjong_v1_tray07_twos.webp" alt="從七張牌中夾起白板放進托盤，左為 front_cam，右為 gripper_cam" width="480"> |

scripted 示範，取自[集合](https://huggingface.co/collections/tc-huang-mahjong/mahjong-v1-sim-demonstrations)中 `tray01_red` 和 `tray07_twos` 資料集的第 0 回合：左邊是 `front_cam`，右邊是 `gripper_cam`，實際速度播放；托盤在 `front_cam` 畫面的右上角。

| 空的托盤                                                                                      | 紅中放進凹槽                                                                                         |
| --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| <img src="../../../assets/media/mahjong_v1_tray_empty.webp" alt="凹槽是空的托盤" width="320"> | <img src="../../../assets/media/mahjong_v1_tray_seated.webp" alt="紅中放在托盤的凹槽裡" width="320"> |

以 Isaac Lab 的 Newton renderer 從 `front_cam` 那一側渲染；牌是直接寫進凹槽，再讓它自然落定。

| 設定             | 定義                                                                                                                                                                  |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 指令             | `Pick up the {name} tile and place it in the tray.`                                                                                                                   |
| 時限             | 20 s                                                                                                                                                                  |
| 場景             | 共用場景加上托盤（`tray_cfg`）：預設固定在 `layout.json` 的位置；設了 `tray_pose_range` 時改成 kinematic，每回合移動                                                  |
| 目標可以擺在哪裡 | 夾取搆得到的範圍內（`grasp.json`），或更近的 `target_radius_m`                                                                                                        |
| 牌周圍的保留空間 | 每張牌周圍保留一個矩形，不碰其他牌和托盤：大小足以容納夾取時手臂的碰撞體，以及夾爪閉合時牌被推動的範圍，依離 pan 轉軸的距離決定，再往外加 5 mm（`keep_out_margin_m`） |

| 隨機化（全部預設關閉） | 移動的對象                                         |
| ---------------------- | -------------------------------------------------- |
| `start_offset_deg`     | 手臂的起始姿勢                                     |
| `arm_pose_range`       | 手臂底座                                           |
| `tray_pose_range`      | 托盤；搭配 `tray_spread_m` 放大保留空間            |
| `front_cam_jitter`     | `front_cam`，沿各軸平移、繞各軸轉動                |
| `grasp_spread_m`       | 不移動任何東西；為會變化夾法的 policy 放大保留空間 |

| 判定       | 條件                                                                      | 參數                                     |
| ---------- | ------------------------------------------------------------------------- | ---------------------------------------- |
| 在手中     | 目標的中心離夾取點 11 mm 以內，也就是牌寬的一半                           | `in_hand_m`                              |
| 抓著       | 離夾取點 20 mm 以內，用來判斷掉落，因為訓練出來的 policy 可能夾在牌的一端 | `held_m`                                 |
| 拿起過     | 目標的中心曾經比擺放時高出 10 mm 以上，一個回合中發生過一次就算           | `lift_m`                                 |
| 放手       | 不在手中，或夾爪關節張開 0.12 rad 以上                                    | `released_rad`                           |
| 在凹槽裡   | 目標底面的四個角都在 39 × 28 mm 的凹槽輪廓內，容許 0.5 mm                 | `POCKET_SLACK_M`；凹槽取自 `layout.json` |
| 放好       | 在凹槽裡、中心在托盤底面上方 11.5 mm、誤差 1 mm 以內，且傾斜不超過 5°     | `layout.json` 的托盤                     |
| `success`  | 連續 1 s 放好並放手，且沒有任何失敗                                       | `dwell_s`                                |
| `pushed`   | 其他牌的牌面角移動超過 1 mm；目標本身不計，因為它會被拿起來               | `max_corner_shift_m`                     |
| `dropped`  | 拿起過之後，連續 1 s 既沒有被抓著，也不在凹槽裡                           | `dwell_s`                                |
| `time_out` | 20 s 內以上都沒發生                                                       | `episode_length_s`                       |

每回合移動的托盤，在它自己的座標系下判定。

在 Newton MuJoCo-Warp 上，夾爪碰到放在凹槽裡的牌時，牌會穿過托盤，所以那裡的放置一定失敗，與 policy 無關。檢查 scripted policy 的 [`run_tray`](../scripts/run_tray.py) 在 Newton 上自動加 `--pick-only`，只判斷夾取（`--no-pick-only` 可以關掉，看放置怎麼失敗）：每張牌都被拿起、升高，並停在離夾取點 `held_m`（20 mm）以內；牌在 Newton 的夾爪裡會滑動，所以比正式的「在手中」（11 mm）寬。

## 立牌

把指定的牌從墊子上拿起來，在立牌點以短邊立起並朝向手臂；字樣朝上或朝下都算（`either_end_up`，預設開啟；[`stand/`](stand/)）。

| 設定             | 定義                                                                                                                           |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| 指令             | `Stand the {name} tile up.`                                                                                                    |
| 時限             | 45 s                                                                                                                           |
| 場景             | 共用場景，沒有托盤                                                                                                             |
| 立牌點           | 立著的牌的中心，相對 `shoulder_pan` 轉軸在 x 方向 0.135 m、y 方向 0.170 m，位在燈箱底板上、墊子 +y 側之外（`spot_from_pan_m`） |
| 目標可以擺在哪裡 | 和托盤任務相同：夾取搆得到的範圍內，或更近的 `target_radius_m`                                                                 |
| 牌周圍的保留空間 | 和托盤任務相同，但改成避開立牌點的淨空區（`stand.json`），而不是托盤                                                           |
| 隨機化           | 手臂的起始姿勢（`start_offset_deg`），預設關閉                                                                                 |

| 判定       | 條件                                                                                  | 參數                            |
| ---------- | ------------------------------------------------------------------------------------- | ------------------------------- |
| 在手中     | 目標的中心離 policy 兩種夾法其中之一的夾持中心 11 mm 以內：立牌的夾法或托盤任務的夾法 | `in_hand_m`                     |
| 拿起過     | 和托盤任務相同，10 mm                                                                 | `lift_m`                        |
| 立好：傾斜 | 字樣的上方，或在 `either_end_up` 下字樣的下方，和鉛直方向的夾角在 10° 以內            | `max_tilt_deg`、`either_end_up` |
| 立好：朝向 | 繞鉛直軸看，牌面朝向和 `shoulder_pan` 轉軸的夾角在 20° 以內                           | `max_face_error_deg`            |
| 立好：位置 | 中心離立牌點 20 mm 以內                                                               | `max_position_error_m`          |
| 立好：高度 | 中心高度和以短邊立著時的高度差在 2 mm 以內                                            | `height_tolerance_m`            |
| `success`  | 四項「立好」都成立且不在手中，連續 1 s，且沒有任何失敗                                | `dwell_s`                       |
| `pushed`   | 和托盤任務相同：其他牌的牌面角移動超過 1 mm                                           | `max_corner_shift_m`            |
| `dropped`  | 拿起過之後，連續 1 s 不在手中、沒有立好，而且在立牌點的淨空區之外                     | `dwell_s`、`stand.json`         |
| `time_out` | 45 s 內以上都沒發生                                                                   | `episode_length_s`              |

放在淨空區裡的牌不算掉落，因為 scripted policy 會把牌放在那裡再重新夾；倒在那裡的牌則會一直跑到時限。

## 牌架

先照立牌任務把指定的牌立在立牌點，再從上方夾起，放進牌架靠端擋的那一格，牌面朝 `front_cam`，字樣朝上或朝下都算，和立牌任務相同（[`rack/`](rack/)）。StandRack 回合開始時牌平放在墊子上；Rack 回合從立牌任務結束的地方開始，目標已經立在立牌點。

| 設定             | 定義                                                                                                                                                  |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| 指令             | `Put the {name} tile in the rack.`                                                                                                                    |
| 時限             | StandRack 70 s；Rack 25 s                                                                                                                             |
| 場景             | 共用場景加上墊子 -y 側外的 7 槽牌架（`rack.usda`），轉向讓靠在後牆的牌面朝 `front_cam`；沒有托盤                                                      |
| 目標可以擺在哪裡 | StandRack：和立牌任務相同。Rack：立在立牌點，中心沿 x、y 各最多偏 5 mm，牌面和 `shoulder_pan` 轉軸的夾角最多 10°（`start_offset_m`、`start_yaw_deg`） |
| 牌周圍的保留空間 | 和立牌任務相同                                                                                                                                        |
| 隨機化           | 手臂的起始姿勢（`start_offset_deg`），預設關閉                                                                                                        |

| 判定       | 條件                                                                                                | 參數                                  |
| ---------- | --------------------------------------------------------------------------------------------------- | ------------------------------------- |
| 在手中     | 目標的中心離 policy 任一種夾法的夾持中心 11 mm 以內：立牌的夾法、托盤任務的夾法，或牌架從上方的夾法 | `in_hand_m`、`rack.json`              |
| 放開       | 不在手中，或夾爪張開超過 `released_rad`                                                             | `rack.json`                           |
| 放好：橫向 | 中心在凹槽兩壁之間，容許 0.5 mm                                                                     | `groove_slack_m`                      |
| 放好：高度 | 中心離「靠在槽底」的高度 1.5 mm 以內                                                                | `seat_height_tolerance_m`             |
| 放好：傾斜 | 順著槽底的斜度往後靠，誤差 4° 以內；字樣的上方，或在 `either_end_up` 下字樣的下方                   | `max_lean_error_deg`、`either_end_up` |
| 放好：朝向 | 牌面和牌架前緣垂直、朝 `front_cam`，誤差 10° 以內                                                   | `max_face_yaw_error_deg`              |
| 放好：端擋 | 牌的側面在端擋面往外 1 mm 到往內 2 mm 之間                                                          | `min_stop_gap_m`、`max_stop_gap_m`    |
| `success`  | 放好且放開，連續 1 s，且沒有任何失敗                                                                | `dwell_s`                             |
| `pushed`   | 和立牌任務相同                                                                                      | `max_corner_shift_m`                  |
| `dropped`  | 拿起過之後，連續 1 s 不在手中、沒有立在立牌點，而且在立牌點與牌架的淨空區之外                       | `dwell_s`、`stand.json`、`rack.json`  |
| `time_out` | 時限內以上都沒發生                                                                                  | `episode_length_s`                    |

## 其他註冊的任務

這些任務也有註冊，判定方式和 [Reach](#reach) 相同，但不用來錄製新資料；牌面集合 `v0` 與 `shared` 只留著重現先前的結果。

| Task ID                                  | 墊子上的牌數 | 牌面                                                                            |
| ---------------------------------------- | ------------ | ------------------------------------------------------------------------------- |
| `Mahjong-Reach{N}-SO101-v1`，N = 1 到 17 | N            | 全部 42 種，每種產生 2 張                                                       |
| `Mahjong-Reach7V0Faces-SO101-v1`         | 7            | `v0`：一萬、二萬、三萬、二筒、二索、紅中、青發；v0 ReachRandom 的七種           |
| `Mahjong-Reach5SharedFaces-SO101-v1`     | 5            | `shared`：二萬、二筒、二索、紅中、青發；`v0` 與 `twos` 共有的五種，用來比較兩邊 |

## 檔案

任務共用的東西放在 [`common/`](common/)；`reach/`、`tray/`、`stand/` 只從它 import，彼此之間不互相 import。`rack/` 是唯一的例外：StandRack 的回合先是一個立牌回合，所以它建立在 `stand/` 的 spec、擺牌與判定上，它的 scripted policy 也建立在立牌的 policy 上。需要 Isaac Lab 的檔案會另外標示。

| `common/`         | 內容                                                                                                                               |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `spec.py`         | `CONTROL_HZ`、`MAX_TILES` 與 `FACE_SETS`                                                                                           |
| `sampling.py`     | 一個回合怎麼擺牌，由各任務的 `sampling.py` 設定；需要夾牌的任務在每張牌周圍保留的空間 `grasp_rooms`，以及目標的範圍 `grasp_radius` |
| `success.py`      | `face_corners`，以及 `tiles_pushed`：每個判定都用它判斷牌有沒有被推動                                                              |
| `mdp/`            | 各任務共用的 reset：`lay_out` 與手臂的起始姿勢；以及終止條件從場景讀取的資料（Isaac Lab）                                          |
| `registration.py` | 依（牌數、牌面組）給每個變體的 gymnasium ID 與 config class 名稱，並註冊                                                           |
| `scene_cfg.py`    | Isaac Lab 裡的 v1 場景，以及它用的物理設定（Isaac Lab）                                                                            |
| `env_cfg.py`      | `TaskEnvCfg`，每個任務的 config 都繼承它：SO-101 的動作設定、觀測、空的 reward、牌與各頻率（Isaac Lab）                            |

每個任務的資料夾結構相同：

| 檔案                | 內容                                                                                                      |
| ------------------- | --------------------------------------------------------------------------------------------------------- |
| `spec.py`           | 任務要求什麼，以及各個門檻                                                                                |
| `instruction.py`    | 指令句子                                                                                                  |
| `sampling.py`       | 這個任務怎麼擺牌，設定 `common/sampling.py`                                                               |
| `success.py`        | 判定，每次一個控制步，對所有環境批次計算                                                                  |
| `tray/pose.py`      | 每個環境的托盤位置，不論有沒有移動（Isaac Lab）                                                           |
| `tray/variation.py` | 托盤任務每回合的場景移動 `TrayVariation`；設定它的旗標在 `scripts/variation_args.py`                      |
| `*_env_cfg.py`      | 任務的 Isaac Lab 設定：場景、事件、終止條件（Isaac Lab）                                                  |
| `mdp/`              | 這個任務的 `lay_out`，以及呼叫判定的終止條件（Isaac Lab）                                                 |
| `config/so101/`     | 這個任務的變體 `TASKS`，由 `common/registration.py` 向 gymnasium 註冊，每個一個 config class（Isaac Lab） |

`common/` 和各任務裡的 `spec.py`、`instruction.py`、`sampling.py`、`success.py` 都不會 import 任何模擬器，所以也能在 uv 環境裡執行和測試（`tests/test_mahjong_isolation.py`）。
