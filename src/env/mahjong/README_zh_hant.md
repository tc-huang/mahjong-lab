# 麻將模擬環境 v1

> [!NOTE]
> v1 取代 [`src/env/lightbox`](../lightbox/README_zh_hant.md)（以下稱 v0）的 Reach task。v1 已經在本機通過驗收，v0 之後另外用一個 commit 刪除。這份文件記錄 v1 的用法、每個決定和它的出處。

讓 SO-101 在燈箱裡，依指令把夾爪固定側的尖點停到指定的麻將牌牌面上。墊子上的牌數從 1 張到十幾張，每個牌數是一個 Isaac Lab task。

## 狀態

| 項目                                  | 狀態                                                                                                                                                                                                                                                                                                                              |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 第 1 到 11 階段                       | 完成；在本機 Docker（Newton MuJoCo-Warp、CPU）驗證，見[驗收結果](#驗收結果)                                                                                                                                                                                                                                                       |
| PhysX（Isaac Sim）                    | 第 13.5 階段在雲端 A40 上通過：測試與 `smoke.py` 都和 Newton 一樣通過，見[驗收結果](#驗收結果)                                                                                                                                                                                                                                    |
| GPU 效能                              | 還沒量；每種牌面的張數等它決定                                                                                                                                                                                                                                                                                                    |
| Scripted policy                       | 第 19 階段修正後在 Newton 和 PhysX 上都通過：17 個 N、136 個回合全部成功（PhysX 修正前 119/136），見[驗收結果](#驗收結果)                                                                                                                                                                                                         |
| 錄製                                  | 第 21 到 26 階段完成，本機 Newton 與雲端 PhysX 都端到端驗證，見[錄製](#錄製)                                                                                                                                                                                                                                                      |
| 托盤 task                             | 第 31 到 47 階段：Tray7TwosFaces、Tray1RedFaces 的 task、scripted policy 與錄製；PhysX 上目標擺滿整塊墊子 128/128；資料集 [`mahjong_v1_tray07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos)、[`mahjong_v1_tray01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray01_red)，見[錄製](#錄製) |
| 立牌 task                             | 2026-10-12：Stand7TwosFaces 的 task 與 scripted policy；目標擺滿整塊墊子、任何朝向，本機 Newton 上 78/80 成功；PhysX 與錄製還沒做，見[立牌 task](#立牌-task)                                                                                                                                                                      |
| `top_cam`、評估、domain randomization | 還沒開始，見[待討論](#待討論)                                                                                                                                                                                                                                                                                                     |
| v0                                    | 還在 `src/env/lightbox`，之後另一個 commit 刪除                                                                                                                                                                                                                                                                                   |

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
| 錄製資料集           | `python -m env.mahjong.tools.record --episodes 1000 --root dataset/mahjong_v1`，見[錄製](#錄製)                                                                                     | Isaac Lab     |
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

| 項目                 | 決定                                                                                                           |
| -------------------- | -------------------------------------------------------------------------------------------------------------- |
| Task                 | Reach、放進托盤的[托盤 task](#托盤-task夾取)、[立牌 task](#立牌-task)；牌架之後再照同一套架構搬過來            |
| 模擬器               | 只用 Isaac Lab，物理引擎可選 PhysX（`physics=isaacsim_physx`）或 Newton MuJoCo-Warp（`physics=newton_mjwarp`） |
| Newton 原生版        | 不再維護；本機 CPU 改用 Isaac Lab 的 `newton_mjwarp`                                                           |
| Isaac Lab            | 維持 develop `c9f9e22c613c3646ba538352de46cbd170560770`                                                        |
| 錄製                 | Isaac Lab 的 HDF5 轉成 LeRobot，每個 N 一個資料集，見[錄製](#錄製)                                             |
| 評估                 | 先不做，見[待討論](#待討論)                                                                                    |
| Domain randomization | 先不做                                                                                                         |
| Reward               | 不做                                                                                                           |

## Task

| 項目     | 決定                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Task ID  | `Mahjong-Reach{N}-SO101-v1`，N 是墊子上的牌數，每個 N 註冊一個 ID                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| 牌面集合 | `spec.FACE_SETS` 的每個集合另外註冊一個 task，墊子上只擺該集合的牌面、每種一張，目標從中均勻抽。`v0`：v0 ReachRandom 的一萬、二萬、三萬、二筒、二索、紅中、青發，task `Mahjong-Reach7V0Faces-SO101-v1`，用來和 v0 的結果對照。`twos`：二萬、二筒、二索、東、紅中、青發、白板，萬筒索都用二、不含花季，和 v0 重疊 5 張，task `Mahjong-Reach7TwosFaces-SO101-v1`。`shared`：v0 和 twos 共同的二萬、二筒、二索、紅中、青發，task `Mahjong-Reach5SharedFaces-SO101-v1`，用來在兩邊都看過的牌面上比較兩種資料訓練的模型。`record.py`、`serve.py` 用 `--faces v0`、`--faces twos`、`--faces shared` 選擇，資料集放在 `reach07_v0`、`reach07_twos` |
| N 的範圍 | 1 到 17：台灣麻將一副胡牌（五組面子加一對）的張數，也是莊家起手的張數                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| 目標     | 夾爪固定側的尖點停在指令點名的牌的牌面上                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| 指令     | `Point at the {name} tile.`，例如 "Point at the Two Dots tile."                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| 時限     | 10 s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 控制頻率 | 30 Hz，和 LeRobot 0.6.1 錄資料與跑 policy 的預設 fps 相同；物理 210 Hz，decimation 7                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 動作     | 六個關節的絕對位置目標，順序 `shoulder_pan` 到 `gripper`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| 起始姿勢 | 每回合從休息姿勢開始：`shoulder_pan` 到 `gripper` 依序 0°、-90°、90°、0°、0°、0°，上臂往後仰、前臂折疊在上方，腕部和夾爪朝前。`ReachEnvCfg.start_offset_deg` 大於 0 時，每個關節離休息姿勢最多這麼多，在關節範圍內均勻抽（`mdp.offset_start`），用回合自己的亂數流，不影響擺牌和 policy 的亂數                                                                                                                                                                                                                                                                                                                                              |

### 成功與失敗

每一步都檢查以下條件。

| 條件     | 內容                                                                                                                                                                                                                                                            |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 判定點   | 夾爪固定側的尖點：固定側列印零件 mesh 沿 gripper 的 -z 最低的頂點，`build_scene.py` 寫進 `layout.json`                                                                                                                                                          |
| 水平     | 尖點投影落在目標牌 22 × 29 mm 的牌面內，用牌自己的座標系算，不內縮                                                                                                                                                                                              |
| 高度     | 尖點在牌面上方 -1 到 10 mm，沿牌自己的 +Z 量；-1 mm 容許接觸時物理引擎的微小穿透                                                                                                                                                                                |
| 停住     | 不另外看關節轉速：尖點連續 1 s 都在牌面和高度範圍內就算停住。2026-10-08 起；之前要求六個關節（含夾爪）都不超過 0.046 rad/s（每個控制步一個編碼器計數），pi0.5 每 10 步換一個 action chunk，懸停時關節一直有 0.2 到 0.8 rad/s 的抖動，即使尖點沒離開牌面也過不了 |
| 停留     | 水平、高度同時成立連續 1 s，以控制步計數（30 步），才算成功                                                                                                                                                                                                     |
| 判定起點 | 預設從回合開始。scripted policy 推開手臂時（[懸停擾動](#懸停擾動)），成功要等擾動結束：那 1 s 的停留整段落在擾動結束之後，由 `bridge.replan` 把該步寫進 `lay_out.judged_from`。推動、停錯牌照常每步判定                                                         |
| 推動     | 墊子上任何一張牌，牌面四個角的位移超過 1 mm，立刻失敗；停在頂板上的牌不算                                                                                                                                                                                       |
| 停錯牌   | 在別張牌的牌面上滿足水平、高度連續 1 s，失敗                                                                                                                                                                                                                    |
| 逾時     | 10 s 內沒有成功或失敗                                                                                                                                                                                                                                           |
| 同時發生 | 同一步裡成功和推動或停錯牌同時成立，算失敗                                                                                                                                                                                                                      |

位移從擺下的位置算起：牌落定時移動的 0.05 到 0.11 mm（第 9 階段實測）算在 1 mm 內，不另外等它穩定。看牌面的四個角而不只看中心，牌被碰到一角而原地轉動也算推動。

### 擺牌

每回合在 env 的 reset 事件裡抽樣，任何 runner（scripted policy、評估、之後的 RL）拿到的回合分布都相同。

| 項目     | 決定                                                                                                                                                                                          |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 目標牌面 | 每回合從 42 種裡均勻抽一種                                                                                                                                                                    |
| 牌面重複 | 目標牌面在墊子上只有一張；干擾牌可以重複，但遵守實體牌組的張數（一般牌 4 張，花牌、季牌 1 張），也不超過 spawn 的張數                                                                         |
| 不重疊   | 用牌轉過角度後的 22 × 29 mm 輪廓判斷（shapely），最小間隙 0 mm；第 11 階段驗收的 68 個回合都沒有推動                                                                                          |
| 在墊子上 | 牌的四個角都在墊子上                                                                                                                                                                          |
| 搆得到   | 牌的四個角離 shoulder_pan 軸都不超過 `reach.json` 的半徑（0.3196 m）。`tools/check_reach.py` 量出這個半徑內墊子上每個 1 mm 格點都搆得到（高度在牌面上，夾爪不低於尖點）；墊子或手臂改了要重量 |
| 方向     | 牌面朝上，yaw 在 360° 內均勻                                                                                                                                                                  |
| 順序     | 先抽目標牌和它的位置，再依序抽干擾牌；同一個 seed 在任何 N 下，目標的牌面和位置都相同                                                                                                         |
| Seed     | 每回合的亂數流是 numpy 對（base seed、env 編號、回合序號）的 `SeedSequence`，寫進 `extras`；訓練用 0 到 999,999，評估從 1,000,000 開始；沒有指定 base seed 時用 0                             |

### 牌名

依世界麻將組織《Mahjong Competition Rules》的用詞。資產 ID 本來就和它一致，不改。

| 牌     | 資產 ID                | 指令裡的名稱                                             |
| ------ | ---------------------- | -------------------------------------------------------- |
| 萬子   | `characters_1` 到 `_9` | One Character、Two Characters、…、Nine Characters        |
| 筒子   | `dots_1` 到 `_9`       | One Dot、Two Dots、…、Nine Dots                          |
| 索子   | `bamboo_1` 到 `_9`     | One Bamboo、Two Bamboo、…、Nine Bamboo                   |
| 風牌   | `wind_*`               | East Wind、South Wind、West Wind、North Wind             |
| 三元牌 | `dragon_*`             | Red Dragon、Green Dragon、White Dragon                   |
| 花牌   | `flower_*`             | Plum、Orchid、Chrysanthemum、Bamboo Flower（和索子區分） |
| 季牌   | `season_*`             | Spring、Summer、Autumn、Winter                           |

數字寫成英文字：PaliGemma 和 SmolVLM2 的 tokenizer 把 "Two" 當一個 token，"2" 會拆成兩個。整句 7 到 10 個 token，SmolVLA 的上限 48、pi0.5 的上限 200（含狀態約 132）都夠用。

### 觀測

| 組別     | 內容                                                                                                                         |
| -------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `policy` | 六個關節角度                                                                                                                 |
| `images` | `front_cam`、`gripper_cam`，RGB，640 × 480，相機給的 uint8，和 LeRobot 錄的一樣，正規化交給 policy；`top_cam` 位置定案後加入 |
| `task`   | 目標牌面的編號，`faces()` 的順序，0 到 41                                                                                    |
| `extras` | `instruction`（每個 env 的指令字串）、`episode`（每個 env 的 base seed、env 編號、回合序號）                                 |

gym 的觀測不能放字串，所以指令放在 `extras`。成功與失敗各是一個 termination term（`success`、`pushed`、`wrong_tile`、`time_out`），由 `termination_manager` 查。

## 場景

| 項目                | 決定                                                                                                                                                                                                                                                                                                                       |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 燈箱、墊子          | 燈箱尺寸是實物；沒有底座，燈箱底板直接放在 z = 0（實機是放在桌上，v0 的 60 cm 底座沒有依據）；燈箱頂板也有 collider，讓牌可以停在上面                                                                                                                                                                                      |
| 墊子位置            | 中心在 shoulder_pan 軸前方 0.23 m（v0 是 0.2324 m，往手臂靠）；手臂和墊子之間仍放得下 v0 的托盤，`layout.json` 的 `tray_zone` 記錄這塊保留區                                                                                                                                                                               |
| 房間光              | 不放；燈箱裡只有燈管                                                                                                                                                                                                                                                                                                       |
| `front_cam`         | Logitech C920，在墊子遠離手臂那側的中線上、正對手臂，見[front_cam 取景](#front_cam-取景)；2026-10-08 取代沿用 v0 位置的 `side_cam`。沿用 v0 的校正；只有相機，沒有相機模型和支架。實機支架所在的位置在模擬裡是空的，scripted policy 要自己避開                                                                             |
| `top_cam`           | Logitech C910，參數之後校正，位置之後討論                                                                                                                                                                                                                                                                                  |
| `gripper_cam`       | 沿用 v0；跟著手臂移動，所以每次出圖前更新它的位姿                                                                                                                                                                                                                                                                          |
| 牌                  | 42 種牌面都產生 Isaac Lab 用的 USD，用 `RigidObjectCollectionCfg` 包成一個 asset                                                                                                                                                                                                                                           |
| 每種牌面 spawn 幾張 | 變數，預設 2 張；花牌、季牌只有 1 張，所以每個 env 是 34 × 2 + 8 = 76 張                                                                                                                                                                                                                                                   |
| 沒用到的牌          | 排在燈箱頂板上，12 × 12 格、間距 4 cm，整副 144 張都放得下；相機都在頂板下面，手臂也碰不到                                                                                                                                                                                                                                 |
| 摩擦                | 牌和夾爪都沒有自己的摩擦材質，用模擬器的預設值：PhysX 靜、動摩擦都是 0.5，Newton MuJoCo-Warp 是 μ = 1.0。原本的值（牌 0.5 / 0.4、夾爪 0.25 / 0.2）都是沒有實測的暫定值；共用資產不改，由 v1 的牌和手臂包裝層取消綁定                                                                                                       |
| 牌的接觸參數        | 只給 Newton MuJoCo-Warp：牌的 collider 設 `mjc:solref` (0.01, 1.0)、`mjc:condim` 4，PhysX 不讀 `mjc:*`。MuJoCo 的預設下，立著的牌一帶點搖晃就停不下來，還會慢慢繞垂直軸轉，見[牌的接觸參數](#牌的接觸參數)                                                                                                                 |
| 手臂的標記球        | 上游資產在底座與夾爪座標系各放一顆半徑 5 mm 的球（`baseframe`、`gripperframe`），purpose 是 guide、不是 collider。RTX 不畫 guide，但 Newton 的 renderer 會畫，`gripperframe` 在兩台相機裡都看得到，實機沒有這個東西；手臂包裝層把兩顆都停用。它也不是成功判定的尖點：在夾爪座標系裡比尖點往活動爪那側偏 21.9 mm、高 6.6 mm |

兩種物理引擎的預設摩擦差一倍，同一個推動情境的結果可能不同，驗收時分開記錄。

76 張牌約 86 萬個三角形，是手臂的兩倍多，大部分停在頂板上。MuJoCo-Warp 的 `njmax`、`nconmax` 依實測調高，見[參數來源](#參數來源)。效能見[驗收結果](#驗收結果)：CPU 上相機算圖佔大部分時間，每種牌面的張數等 GPU 量過再決定。

### front_cam 取景

目標牌從 42 種牌面均勻抽，policy 要從第三人稱相機認出一到九萬、花牌、季牌。pi0、pi0.5 把 640 × 480 縮到 224 × 168 再補成 224 × 224，牌面剩下的像素決定認不認得出來。v0 的紀錄（[experiments/mahjong 的牌面辨識檢查](../../../experiments/mahjong/README_zh_hant.md#牌面辨識的肉眼檢查)）顯示，`side_cam` 在 224 下萬子的筆畫數不可靠，裁到墊子後大多看得出。

`front_cam` 依擁有者的優先順序取景：

1. 整塊墊子入鏡。
2. 畫面裡只有燈箱底板，看不到它的邊緣與牆：畫面四個角的視線都落在底板內。
3. 畫面下緣露出一點墊子外的底板，黑白交界在畫面裡。
4. 實機支架放得下：底座（7 cm 見方，桿子在鏡頭後 3.1 cm）不壓到墊子，手臂碰不到支架，鏡頭高度不超過 35 cm。
5. 在以上條件下，牌面越大越好。

結果是鏡頭離 shoulder_pan 軸 (0.374, 0, 0.31) m、看向 (0.216, 0, 0) m，也就是在墊子遠端外 3.9 cm、離底板 31 cm、往下 63°；鏡頭越低牌面越大，31 cm 是整塊墊子還放得進畫面的最低高度。鏡頭原本在墊子遠端外 9 mm（往下 68.5°，牌面中位數 19.9 px），但目標在墊子遠端中央時，腕部相機座會穿進支架的桿子 3.3 mm，所以整組往後移 3 cm，見[待實測](#待實測)。用 pinhole 投影在墊子上搆得到的範圍內隨機擺牌（位置、yaw 均勻）估算，pi0 224 輸入裡牌面短邊的像素：

| 相機                     | 中位數 | 第 5 百分位 | 墊子 | 手臂                                          |
| ------------------------ | ------ | ----------- | ---- | --------------------------------------------- |
| `front_cam`              | 18.3   | 13.6        | 整塊 | 只有腕部以下                                  |
| `side_cam`（v0 的位置）  | 14.5   | 9.4         | 整塊 | 只露出一角                                    |
| 正對手臂、整支手臂也入鏡 | 8.9    | 6.4         | 整塊 | 整支；鏡頭要退到背牆外 0.13 m，支架放不進燈箱 |

- 投影估算的方法先用 `side_cam` 對過 v0 實測的牌面外接框（中位數 19.5、裁切後 27.3 px，實測約 20、28 px）。
- 墊子靠鏡頭的兩個角離畫面左右邊只有約 5 px，下緣的底板約 17 px（0.7 cm）。實機擺放的誤差可能切掉墊子的角，擺好後要用[相機對照](#待討論)確認。
- 代價：手臂朝鏡頭伸過來，前臂、腕部和腕部相機會擋住墊子中央約三分之一；手臂休息時只看得到夾爪尖端。
- 在本機 Newton 渲染確認過（`outputs/front_cam_check/opposite_clean/`，未進版控）。

### 牌的接觸參數

2026-10-12 移植立牌 task 時發現：MuJoCo 預設的接觸參數下，立著的牌（22 × 17 mm 的一端著地）只要帶一點前後搖晃就停不下來，高度在 0 到 -2 mm 之間跳，還會慢慢繞垂直軸轉。手臂放手時牌一定帶點搖晃；平放的牌不受影響。所以牌的 collider 加上兩個 MuJoCo 接觸參數，由 `scripts/mahjong/scene/tiles.py` 寫進 `tiles/<face>.usda`。PhysX 不讀 `mjc:*`（托盤資產的 `mjc:priority` 也是如此，托盤 task 在 PhysX 上照常驗收），所以只有 Newton 改變。

| 參數         | 值                                                    | 理由                                                                                                                                                                                                                    |
| ------------ | ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mjc:solref` | (0.01, 1.0)：時間常數從預設 0.02 s 減半，阻尼比維持 1 | 接觸越硬越接近真實的牌、PP 板與夾爪；MuJoCo 要求時間常數至少是步長的 2 倍，210 Hz 時是 9.5 ms。兩個 collider 接觸時取兩者的平均，牌對底板、墊子、夾爪實際是 0.015 s，牌對牌是 0.01 s。靜置時下陷從 0.11 mm 變成 0.06 mm |
| `mjc:condim` | 4：滑動摩擦加上扭轉摩擦，係數用 Newton 預設的 5 mm    | 牌整面著地，真實的扭轉摩擦力臂是接觸面各點到中心的平均距離，μ = 1.0 時立著約 7.5 mm、平放約 9.8 mm；預設的 5 mm 比真實小，不會讓牌比實物更難轉。只有滑動摩擦（condim 3）時，搖晃的牌會一直繞垂直軸漂移                  |

阻尼比沒有調：搖晃不停不是阻尼不足，提高阻尼比反而更糟（下表）。為什麼預設參數下搖晃不衰減，沒有追到 MuJoCo 內部的機制，以上是實驗結果。來源：MuJoCo 官方文件 Modeling 的 Contact parameters（`solref` 的意義、時間常數下限、兩個 collider 的混合規則）。

手臂不動，把牌直接擺成立著、給它初速度，最後 3 s 的高度範圍與繞垂直軸的轉動（本機 Docker，Newton，2026-10-12）：

| 設定                                        | 繞 x 軸 0.5 rad/s           | 繞 y 軸 0.5 rad/s            |
| ------------------------------------------- | --------------------------- | ---------------------------- |
| 預設                                        | -1.76 到 -0.09 mm，轉 0.2°  | -1.59 到 -0.74 mm，轉 -14.9° |
| `condim` 4                                  | -1.05 到 -0.09 mm           | 停在 -2.00 mm，轉 -0.5°      |
| `condim` 6（再加滾動摩擦）                  | -1.49 到 -0.09 mm           | -0.10 mm                     |
| `solimp` (0.95, 0.99, 0.0005, 0.5, 2)       | -0.57 到 -0.06 mm           | 停在 -1.97 mm，轉 +3.3°      |
| `solref` (0.02, 2.0)                        | -0.75 到 -0.21 mm           | -1.95 到 -0.21 mm            |
| `solref` (0.01, 1.5)                        | -0.99 到 -0.07 mm           | -0.36 到 -0.08 mm            |
| `solref` (0.01, 1.0)                        | -0.52 到 -0.04 mm           | -0.26 到 -0.04 mm            |
| **`solref` (0.01, 1.0) + `condim` 4，採用** | **-0.41 到 -0.04 mm，不轉** | **-0.05 到 -0.04 mm，不轉**  |

繞垂直軸轉的初速度（0.5、2 rad/s），每種設定都很快停下；水平滑動 0.02 m/s 時，採用的設定最後 3 s 是 -0.29 到 -0.04 mm，預設是 -0.61 到 -0.09 mm。立牌的 scripted policy 原型（還沒進 repo）在 Newton 上 16 個起點、牌立在同一點的結果：

| 設定           | 立起  | 牌面朝向偏差                     | 手臂停住 3 s 內的高度                     |
| -------------- | ----- | -------------------------------- | ----------------------------------------- |
| 預設           | 16/16 | -6.6° 到 +2.8°                   | 在 -1.84 到 -0.09 mm 之間跳               |
| 只改 `solref`  | 16/16 | 15 個 -2.7° 到 -1.5°，1 個 +9.9° | 1 個停在 -0.94 mm，其餘 -0.66 到 -0.04 mm |
| 兩項都改，採用 | 16/16 | -1.7° 到 -1.6°                   | -0.80 到 -0.04 mm，最後 -0.25 到 -0.04 mm |

只改 `solref` 不用動 `njmax`，但牌偶爾還是會轉到約 10°；之後的牌架 task 要從上方夾立著的牌，驗證過的朝向誤差只到 ±10°，所以兩項都改。

**對其他 task 的影響。** `condim` 4 讓牌的每個接觸多一列約束（elliptic cone 每個接觸是 1 列法向加 condim - 1 列摩擦，3 列變 4 列），17 張牌時約束列數峰值從 1,122 升到 1,495，超過原本的 `njmax` 1200：接觸被丟掉，Reach17 的 scripted policy 4 個回合全部判定推動。`njmax` 改成 1800 之後恢復，見[參數來源](#參數來源)。接觸數不變，`nconmax` 不動。改動後的驗收（2026-10-12，本機 Docker，Newton，CPU）：

| 驗收                                                                            | 結果                                                                                                                                                     |
| ------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pytest tests/test_mahjong_scene.py`                                            | 6 個通過                                                                                                                                                 |
| `run_scripted.py --num-tiles 7 17 --envs 4 --episodes 2`                        | 兩個 N 都 8/8 成功；成功花的時間、懸停、尖點誤差、間隙和改動前相同；約束列數峰值 1,335（N = 7）、1,495（N = 17）。全 42 種牌面時 N = 7 也超過原本的 1200 |
| `run_scripted.py --num-tiles 7 --faces twos --envs 4 --episodes 2`              | 8/8，數值和改動前相同；約束列數峰值 595 變 791                                                                                                           |
| `run_tray.py --pick-only --envs 8 --episodes 4 --seed 1 --target-radius 0.3413` | 32/32 夾起，抬升 36.5 到 42.3 mm，牌在手中對規劃的偏差 x -6.3 到 -5.2、y -1.2 到 0.5、z -1.7 到 2.1 mm；改動前也是 32/32，只有 z 的上限是 1.9 mm         |

PhysX 沒有重驗：它不讀 `mjc:*`，下次在雲端跑 PhysX 時順便跑一次 `smoke.py` 和托盤驗收確認。

## Scripted policy

用來產生示範資料的 scripted policy。它直接讀 env 的狀態（目標牌的位姿），不看影像，在手臂自己的 Newton 與 MuJoCo 模型上規劃，所以和場景用哪個物理引擎無關。實作在 `scripted/`：`reach_policy.py` 規劃每個回合，`feedforward.py` 補償伺服的下垂，`bridge.py` 讀 env 的狀態、在每個回合開始時重新規劃。Newton 和 PhysX 上 17 個 N、136 個回合都成功，見[驗收結果](#驗收結果)；執行方式見[工具](#工具)。

### 研究與框架的做法

| 來源                                                                                                                                  | 接近方式                                                                                  | 預備點         | 切換條件                                            |
| ------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | -------------- | --------------------------------------------------- |
| [ALOHA / ACT `scripted_policy.py`](https://github.com/tonyzhaozh/act/blob/main/scripted_policy.py)                                    | 有時間戳的 waypoint，末端在笛卡兒空間線性內插，開迴路                                     | 目標上方 8 cm  | 時間                                                |
| [Isaac Lab `lift_cube_sm.py`](https://github.com/isaac-sim/IsaacLab/blob/main/scripts/environments/state_machine/lift_cube_sm.py)     | 狀態機 REST、物體上方、物體；動作是末端絕對位姿，由 `DifferentialIKController` 轉成關節角 | 目標上方 10 cm | 位置誤差小於 1 cm，且停留超過最短時間（0.2 到 1 s） |
| [ManiSkill PickCube](https://github.com/haosulab/ManiSkill/blob/main/mani_skill/examples/motionplanning/panda/solutions/pick_cube.py) | mplib screw motion，先到預備點再到抓取位姿                                                | 目標上方 5 cm  | 規劃完成                                            |
| [RLBench](https://arxiv.org/abs/1909.12271)                                                                                           | 建立任務時給的 waypoint，由 motion planner 連接                                           | 依任務         |                                                     |

共同點：先到目標上方的預備點，再垂直下降，到位後才換下一段。這些框架用的是剛性高的工業手臂，容差在公分等級，都沒有處理重力下垂；我們的伺服只有 P 控制、容差是毫米等級，所以要另外補償，見[重力下垂](#重力下垂)。

2026-10-07 查閱。原始碼讀的是各專案的 main 分支，Isaac Lab 的不是本專案用的 `c9f9e22`；RLBench 只讀了論文摘要。

### 設計

| 項目       | 決定                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 階段       | 休息姿勢 → 目標上方的預備點 → 垂直下降到懸停高度 → 停住，由 env 判定停留 1 s。依時間切換，像 ACT 的 scripted policy：第 16 階段的量測就是這樣跑的，已經滿足所有餘量；Newton 上關節會停在摩擦死區裡，「誤差在門檻內」不一定達得到                                                                                                                                                                                                                                                                  |
| IK         | Newton `IKSolver`，和量 `reach.json` 的是同一套；第 9 階段驗證過它和 Isaac Lab 的 FK 差 6.4 × 10⁻⁸ m。先解懸停點，要求沒有碰撞體比尖點低，通過的解依關節空間離目前姿勢由近到遠試；再從懸停點沿垂直線每 1 mm 往上解到預備點，整條路徑不讓碰撞體低於懸停點，像 MoveIt 從抓取點往回規劃接近路徑：所有點一次批次從懸停解出發解完，相鄰兩點的關節都轉不到 2° 才採用，像 MoveIt 的 `jump_threshold`（逐點解時最多 0.38°，換構形是幾十度）；否則逐點解，每點以下面那點的解為起點。走不通就換下一個懸停解 |
| 下垂補償   | 前饋：送出的目標 = 想要的角度 +（τ + 摩擦 × 最後的轉動方向）/ kp；τ 是規劃的 q、q̇、q̈ 的逆動力學（慣性、armature、重力、阻尼），在另外建的 MuJoCo 手臂模型上用 `mj_inverse` 算，PhysX、Newton 和實機都能用。摩擦項只在 Newton 上加，見[重力下垂](#重力下垂)                                                                                                                                                                                                                                        |
| 預備點高度 | 每回合在 5 到 10 cm 內均勻抽：下限是 ManiSkill 的 5 cm，上限是 Isaac Lab 的 10 cm；下降路徑全程不讓碰撞體低於懸停點                                                                                                                                                                                                                                                                                                                                                                               |
| 懸停高度   | 每回合在 3 到 8 mm 內均勻抽：第 19 階段修正後，尖點停住的高度偏差在 −2.6 到 +1.64 mm，下限讓尖點不碰牌面，上限讓它不超過 10 mm                                                                                                                                                                                                                                                                                                                                                                    |
| 隨機性     | 兩個高度用自己的亂數流，不影響擺牌；同一個 seed 擺出同樣的牌                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| 動作時間   | 兩段：目前姿勢到預備點在關節空間走直線，預備點到懸停點沿上面解出的路徑走；都用 min-jerk 時間律，時長讓路徑上最快的關節峰值速度不超過伺服速度上限（`layout.json` 的 `max_velocity`，4.94 rad/s）的一半；休息姿勢到懸停 1.0 到 2.2 s                                                                                                                                                                                                                                                                |
| 夾爪       | 全程閉合在下限 -10°，和量 `reach.json` 時相同                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 起始偏移   | 由 env 的 `start_offset_deg` 決定（見 [Task](#task) 的起始姿勢），policy 照常從當下的姿勢規劃，示範的標籤自然正確                                                                                                                                                                                                                                                                                                                                                                                 |
| 懸停擾動   | `ReachPolicy(perturb=True)`，預設關閉；見[懸停擾動](#懸停擾動)                                                                                                                                                                                                                                                                                                                                                                                                                                    |

兩個高度改成隨機是擁有者的決定。[Belkhale 等人，NeurIPS 2023](https://arxiv.org/abs/2306.02437) 指出，同一個狀態下示範動作不一致（action divergence）會降低資料品質，而且狀態多樣性不一定有益：每回合抽到的高度從影像和關節角度看不出來，手臂在同一個位置時，示範有時往下、有時繼續往上，正是這種情況。之後如果訓練結果受影響，可以改回固定高度。

### 懸停擾動

DART 式的示範（[Laskey 等人，CoRL 2017](https://arxiv.org/abs/1703.09327)）：手臂停在懸停點時，送給伺服的目標把尖點推開一點再帶回來，但每一步的標籤仍是懸停點原本的目標。模型因此看過「已經偏掉」的畫面和 state，並學到從那裡拉回原位。實機上的 pi0.5 停在牌上後會慢慢漂走、換到別張牌，漂到換牌前尖點滑了 3 到 29 mm（[第一次實機測試的問題 5](../../../experiments/mahjong/v1_pi05_real_first_test_zh_hant.md#問題-5停在牌上之後換到別張牌)），原本的示範只有約 1 s 完全靜止的懸停，沒有示範過拉回來。

| 項目     | 決定                                                                                                                                                                                                                             |
| -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 只在懸停 | 懸停的目標是固定的姿勢，手臂被推到哪裡都指回原位；之前的移動照時間切換，被推開後下一步的目標只是時間表上的點，不一定是修正的方向                                                                                                 |
| 次數     | 每回合 1 到 2 次                                                                                                                                                                                                                 |
| 一次擾動 | 在懸停點停 0 到 0.5 s → 尖點沿直線移到偏移點，0.4 到 1.0 s → 停 0 到 0.3 s → 沿原路回來，0.3 到 0.6 s；都是 min-jerk，關節峰值速度不超過規劃的上限                                                                               |
| 偏移     | 水平：半常態分布 σ 6 mm、上限 20 mm，方向均勻，多數不超過半個牌面寬（11 mm）；往上：0 到 10 mm 均勻，且尖點至少在牌面上方 4 mm（比懸停高度下限多 1 mm，留給追不上目標的誤差）；`wrist_roll`：常態分布 σ 3°、上限 10°，沿路線性轉 |
| 不碰牌   | 路線每 1 mm 解一次 IK，整條路線加上 `wrist_roll` 的轉動都不讓碰撞體低於懸停點；所有牌面同高，所以碰不到任何一張。解不出來就重抽，16 次都不行就省略這一次                                                                         |
| 標籤     | `actions` 記送出的目標（含擾動），`intended_actions` 記原本的目標；轉換器用後者當 LeRobot 的 `action`。沒有擾動時兩者相同                                                                                                        |
| 成功判定 | 擾動結束後，在成功範圍內停滿 1 s 才算成功（[成功與失敗](#成功與失敗)的判定起點）                                                                                                                                                 |
| 亂數     | 接在 policy 原本的亂數流之後抽，同一個 seed 的規劃和不加擾動時一樣                                                                                                                                                               |

範圍是依實機的漂移推出來的起點，還沒驗證。照 DART 的作法，之後要用新模型在模擬裡長時間懸停（`serve.py --full-length`）量它實際漂多遠，再回頭調整。

2026-10-10 在本機 Docker（Newton，CPU）試跑，`run_scripted.py --num-tiles 7 --faces twos --envs 8 --episodes 4 --start-offset-deg 5`：

| 設定     | 結束方式  | 成功花的時間 | 最低碰撞體離牌面最少 |
| -------- | --------- | ------------ | -------------------- |
| 加擾動   | 32 個成功 | 3.1 到 6.2 s | 2.2 mm               |
| 不加擾動 | 32 個成功 | 2.0 到 3.1 s | 1.8 mm               |

兩組都沒有推動牌，約束列數峰值相同。間距的最小值來自懸停本身的下垂（停住後尖點比規劃低最多 2.6 mm），擾動沒有讓它變小。

### 重力下垂

**伺服怎麼出力。** STS3215 在位置模式下是 P 控制器（LeRobot 0.6.1 寫入 P 16、I 0、D 32）。照 BAM 的擬合，它的力矩是

```
τ = kp · (q_goal − q) − b · q̇
```

`q_goal` 是送出的目標角度，`q` 是實際角度；kp 18.2 N·m/rad 是 P 16 對應的剛度，b 1.26 N·m·s/rad 是黏滯摩擦加反電動勢。出力和「離目標多遠」成正比：不離開目標，就不出力。

**為什麼會停在目標下方。** 靜止時（q̇ = 0），伺服的力矩必須剛好撐住重力力矩 g(q)：

```
kp · (q_goal − q) = g(q)   →   q_goal − q = g(q) / kp
```

手臂一定要比目標低一點，伺服才有力氣撐住它。這是沒有積分項的控制器在有負載時的穩態誤差，不是 bug；[Modern Robotics](https://modernrobotics.northwestern.edu/nu-gm-book-resource/11-4-motion-control-with-torque-or-force-inputs-part-1-of-3/) 第 11 章的說法是，重力讓誤差方程式變成非齊次，誤差不會收斂到 0。

**有多大。** [手臂 README 的「影響」](../../../assets/robots/so_follower/README_zh_hant.md#影響)實測：以零點為目標，`shoulder_lift` 下垂 1.77°、`elbow_flex` 1.45°、`wrist_flex` 0.32°，各連桿最多移動 14.5 mm。反推肩部撐的重力力矩約 0.0309 rad × 18.2 ≈ 0.56 N·m。角度誤差沿著手臂放大，尖點離肩部約 0.3 m，0.03 rad 就是 1 cm 左右；第 9 階段量到的也是 1.3 cm。高度容差只有 -1 到 10 mm，不補償就會失敗，甚至壓到牌。

**為什麼不調高 kp。** kp 是照實機擬合的，實機的 P 由 LeRobot 固定為 16。模擬改用更大的 kp，就和實機不一樣，學到的動作搬到實機會不準。對照：Menagerie 的 kp 998 能把零點維持在 0.33 mm 內，但 P 16 的 STS3215 做不到。

**解法：前饋。** 誤差 g(q) / kp 算得出來，就預先把目標加上去：

```
q_goal = q_want + g(q_want) / kp + b · q̇_want / kp
```

第二項抵消重力，靜止時實際角度就落在 `q_want`；第三項抵消移動時的阻尼拖累。g(q) 用手臂的動力學模型（各連桿的質量與質心），以遞迴牛頓-尤拉法計算。v0 的 `ServoFeedforward` 這樣做，零點維持在 0.08 mm 內，移動中每個關節約差 1°。

移動時還要加上讓手臂加速和減速的力矩，也就是完整的逆動力學（[Modern Robotics](https://modernrobotics.northwestern.edu/nu-gm-book-resource/11-4-motion-control-with-torque-or-force-inputs-part-1-of-3/) 第 11.4 節的前饋）：

```
τ      = M(q) · q̈_want + c(q, q̇_want) + g(q) + b · q̇_want
q_goal = q_want + τ / kp
```

M 是慣性矩陣，含馬達轉子的 armature；c 是科氏力與離心力。靜止時 q̇、q̈ 都是 0，τ 就只剩 g(q)。v1 用 MuJoCo 的 `mj_inverse` 算 τ，關掉約束（`mjDSBL_CONSTRAINT`），讓關節極限和庫倫摩擦不混進來，摩擦另外加。

v1 的實作是 `scripted/feedforward.py`：`newton.solvers.SolverMuJoCo` 從手臂 USD 建出 MuJoCo 模型，kp、阻尼和 armature 也從那裡讀，和 Isaac Lab 驅動器用的 `layout.json` 同一個來源。2026-10-07 在 Docker（Newton，CPU）實測，`Sampler` 抽出的 6 個目標牌上方 4.5 mm，維持 1.5 s：不補償時尖點最多偏 11.5 mm，往下掉 2.7 到 9.6 mm，`shoulder_lift` 少 1.95°、`elbow_flex` 少 0.88°；加上前饋後最多偏 0.002 mm。`tests/test_mahjong_feedforward.py` 每次重驗：不補償要偏過高度下限的 1 mm，補償後要在 `IK_TOLERANCE`（0.1 mm）內。

**補不掉的部分。** 前饋只補得了算得出來的力：

- 庫倫摩擦：實機約 0.2 N·m，0.2 / 18.2 ≈ 0.6°，方向看手臂從哪邊轉過來；只算肩部，尖點就可能偏約 3 mm。Newton 從手臂 USD 的 `newton:friction` 讀到同樣的 0.2 N·m（Isaac Lab 的 `joint_friction_coeff`），PhysX 不讀 USD 裡的這一項，所以 Newton 和實機有，PhysX 沒有；Isaac Lab 致動器的 `friction` 可以給 PhysX 同樣的力矩門檻，第 19 階段決定先不加。對規劃好的動作，每個關節最後往哪轉是已知的，所以前饋可以補它，見下面的實測；剩下的是死區裡停在哪一點的不確定。
- 質量模型的誤差：連桿質量由網格、PLA 密度和填充率估算，不是實秤。
- 接觸力。

所以懸停高度的範圍要扣掉這些殘差，不能用滿 -1 到 10 mm。

**移動中的誤差（第 19 階段）。** 第 18 階段 Newton 上 136 個回合都成功，但第 19 階段在 PhysX 上，同一個 policy 每 8 個回合就推到 1 次牌：下降一結束，尖點比規劃低 3 到 7 mm，之後才回到懸停點。查下來有兩個原因，彼此掩蓋：

- **Newton 的阻尼算了兩次。** 手臂 USD 照 BAM 的 `to_mujoco`，把 b 寫成關節本身的阻尼，致動器沒有 kv；`assets/so101.py` 又在 Isaac Lab 的驅動器設了 `damping=b`。Newton 兩個都讀，總阻尼 2b；PhysX 不讀 USD 的關節阻尼，總共 b。多一倍的阻尼讓 Newton 上的手臂慢下來，下降結束時還落後規劃約 15 mm，所以看不出過衝。修法是 `ServoDampingCfg`：Newton 的驅動器阻尼設 0，PhysX 照舊設 b，兩邊都只有一份。
- **沒補慣性。** 舊的前饋只有 g(q) 和 b · q̇，沒有 M(q) · q̈。阻尼正確時，手臂減速不夠，下降結束時往下衝過頭。

在 Newton 上把阻尼改成一份、拿掉摩擦，就重現了 PhysX 的過衝：8 個回合推到 4 個，最深比規劃低 9 mm。加上 M(q) · q̈ 以後，8 個都成功，最多低 1.7 mm。

**實測（第 16 階段，阻尼還算兩次、前饋還沒有慣性項）。** 2026-10-07 在 Docker（Newton，CPU），`Sampler` 前 64 個回合的目標牌上方 4.5 mm，從休息姿勢經 5 cm 的預備點下降，關節峰值速度為伺服上限的一半，到位後停 1 s：

| 補償                                        | 尖點偏差（8 個目標） | 高度偏差                                                                      |
| ------------------------------------------- | -------------------- | ----------------------------------------------------------------------------- |
| 只有重力前饋                                | 最多 3.40 mm         | +0.4 到 +2.95 mm，停在上方                                                    |
| 加上回授微調（`hold_pose.py` 的做法，0.3°） | 最多 1.65 mm         | −1.54 到 −0.04 mm；門檻改成編碼器一格 0.088° 時，2 s 內收斂不了，在死區裡來回 |
| 加上摩擦前饋（採用）                        | 最多 1.69 mm         | −1.06 到 +0.26 mm                                                             |

採用的做法在 64 個目標上：高度偏差 −1.82 到 +1.69 mm（中位數 −1.30），水平最多 2.79 mm，關節最多偏 0.59°，接近死區的 0.63°；下降時尖點離牌面最低 2.68 mm。關節峰值速度取伺服上限的 0.1、0.25、0.5、1 時，移動中尖點偏離規劃路徑最多 6.6、9.3、12.3、20.7 mm，停住後的偏差則和速度無關。

**沒選的做法。**

| 做法                                       | 為什麼不選                                                                               |
| ------------------------------------------ | ---------------------------------------------------------------------------------------- |
| 回授逐步修正（積分，像 `hold_pose.py`）    | 不需要模型，但要時間收斂，下降途中仍會下垂；Modern Robotics 也提醒積分項可能讓系統不穩定 |
| Isaac Lab 的 `gravity_compensation_forces` | `c9f9e22` 只有 Newton 後端實作，PhysX 會拋出 `NotImplementedError`；實機也用不到         |

### 待實測

預備點高度、懸停高度範圍和速度比例已經在第 16、19 階段量完，結果見[參數來源](#參數來源)。

| 項目         | 怎麼量                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 實機支架     | `front_cam` 的支架在墊子遠端外、正對手臂，模擬裡是空的；`layout.json` 的 `cameras.front_cam.stand` 記著它：照 v0 的支架模型，桿子截面 1.5 cm、立在 C920 模型的螺孔下（鏡頭後約 3.05 cm），底座 7 cm 見方，C920 機身照模型的外框。`tools/check_stand.py` 把目標擺在擺牌規則允許的最遠處（中線與兩側每 2 cm、yaw 每 30°），從休息姿勢在兩種高度的兩端各規劃一次，每次換 16 個 IK 起點的 seed：IK 的起點決定手臂的構形，同一個目標在中線上，16 個 seed 讓桿子的空隙從 16.5 到 37.8 mm 不等。2026-10-08 共 4,992 條規劃，最近是腕部相機座離桿子 16.5 mm（目標在中線、x = 0.094 m，seed 4），機身 54.5 mm、底座 60.6 mm。鏡頭原本在墊子遠端外 9 mm 時會穿進桿子 3.3 mm，見[front_cam 取景](#front_cam-取景)。量的是規劃的姿勢，不含伺服下垂與追蹤誤差，門檻 1 cm 留給它們；實機也要確認 |
| 實機靜態下垂 | 上面的下垂量都是在模擬裡量的，實機沒有直接量過；`hold_pose.py` 用回授修正，量不到。做法：幾個懸停姿勢送固定目標、不做回授修正，從角度較大和較小的一側各接近一次，各維持 2 s，和 `feedforward.py` 的 g(q) / kp 比；兩側的平均看重力模型準不準，兩側的差看摩擦。為什麼要量見 [第一次實機測試的 5.6](../../../experiments/mahjong/v1_pi05_real_first_test_zh_hant.md#56-下垂怎麼產生)                                                                                                                                                                                                                                                                                                                                                                                                 |

## 托盤 task（夾取）

依指令從墊子上夾起指定的牌，放進手臂和墊子之間的方形托盤凹槽。先只做 7 張牌、twos 牌面，和 Reach 的 `reach07_twos` 實驗對齊。實作在 `tasks/tray/`，擺牌、觀測、起始姿勢沿用 Reach。實機上牌可能擺在墊子任何地方，所以遠處的牌讓手指往外傾斜去夾，整塊墊子都夾得到。2026-10-11 在雲端 PhysX 上，目標擺滿整塊墊子時 scripted policy 128 個回合全部成功，見[托盤的驗收結果](#托盤的驗收結果)。

### 托盤的定義

| 項目    | 決定                                                                                                                                                                                                                                 |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Task ID | `Mahjong-Tray7TwosFaces-SO101-v1`                                                                                                                                                                                                    |
| 指令    | `Pick up the {name} tile and place it in the tray.`，擁有者指定                                                                                                                                                                      |
| 時限    | 20 s，沿用 v0 TrayRect；scripted demo 實際 6.9 到 9.7 s，之後可以像 Reach 一樣縮短                                                                                                                                                   |
| 抓法    | 夾住牌的 22 mm 寬邊（牌的 x），兩個方向都可以；靠近手臂時從正上方，遠處手指往外傾斜需要的最少角度，見[夾取搆得到的範圍](#夾取搆得到的範圍)；指尖在牌底上方 7.4 mm（v0 的 2.4 mm 加 `POCKET_GRASP_RAISE` 5 mm，越過凹槽指槽的 ledge） |
| 觀測    | 和 Reach 相同：六個關節、`front_cam`、`gripper_cam`、目標牌面編號                                                                                                                                                                    |

### 托盤的成功與失敗

| 條件     | 內容                                                                                                                                                                                                                                                                                                                                        |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 牌在手中 | 目標牌中心離夾取點不到 11 mm（半個牌寬）；夾取點在夾爪座標系的位置由 `check_grasp.py` 寫進 `grasp.json`，env 不必 import Newton                                                                                                                                                                                                             |
| 放好     | 照 v0 的 `tile_seated`：牌底四角都在凹槽輪廓內（容許 0.5 mm）、中心高度誤差不超過 1 mm、傾斜不超過 5°                                                                                                                                                                                                                                       |
| 成功     | 放好而且放手，連續 1 s。放手是不在手中，或夾爪張開到 0.12 rad 以上（`released_rad`，v0 實測 0.12 放得開、0.10 會把牌卡在指尖；夾著牌時夾爪停在 0.098）。比 v0 多「放手」：放進托盤指的是放手，夾著牌停在凹槽裡不算。原本只認「不在手中」，pi0.5 25K 有 2/84 回合牌已平放在槽裡、夾爪也張開，只是沒移開，就等到逾時，2026-10-14 加上張開夾爪 |
| 推動     | 干擾牌的四角位移超過 1 mm；目標牌本來就會被夾走，不算                                                                                                                                                                                                                                                                                       |
| 掉落     | 目標牌抬起過（中心比擺下時高 10 mm 以上，小於一張牌厚，掉在別張牌上也算）之後，離夾取點超過 20 mm（`held_m`：半個牌長加上夾緊時滑動的 4 mm）、也不在凹槽輪廓內，連續 1 s。原本用「牌在手中」的 11 mm，學習的 policy 夾在牌的一端時，牌還在空中就被判掉落（ACT 50K 的 50 回合裡有 8 回合，偏 11 到 17 mm），2026-10-12 改                    |
| 逾時     | 20 s 內沒有成功或失敗                                                                                                                                                                                                                                                                                                                       |

### 托盤

v0 的 `tray_rect_5x3mm`（凹槽 39 × 28 mm，長軸朝燈箱後牆），固定不動，由 `scripts/mahjong/scene/tray.py` 包成 `tray.usda`，只有托盤 task 生成，Reach 的場景與畫面不變。

| 項目           | 決定                                                                                                                         |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| 位置           | 手臂和墊子之間，+y 側（手臂的左邊）和墊子的邊對齊，離墊子近端 1 cm，擁有者指定；`front_cam` 看得到整個托盤，離畫面上緣 22 px |
| 為什麼不在中線 | 中線上時，休息姿勢的夾爪從鏡頭前方垂在凹槽正上方，擋住凹槽                                                                   |
| 顏色           | 黑色 PLA，放在白色 PP 底板上，輪廓清楚；凹槽在托盤裡是黑對黑，Newton 的平光渲染下較暗，邊緣看得出                            |
| 摩擦           | 拿掉 v0 托盤的 PLA 材質，和牌、夾爪一樣用引擎預設值                                                                          |
| 凹槽底下       | 和墊子一樣墊一個 5 cm 的隱形 collider；它擋不住 MuJoCo-Warp 的下沉，見[托盤的限制](#托盤的限制)                              |

### 托盤的擺牌

沿用 Reach 的 `Sampler`，加上淨空區（`sampling.Clearance`）；不給的時候 Reach 的抽樣不變（5 種設定、1,500 個回合逐一相同）。

| 項目         | 決定                                                                                                                                                                                                                                                                                 |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 目標的範圍   | 四角都在 `grasp.json` 的夾取半徑內，也就是整塊墊子（`TraySpec.target_radius_m` 預設 None）：實機上牌可能擺在墊子任何地方。PhysX 上整塊墊子 128/128 之前，預設是第一版驗收過的 0.2298 m。env 的 `target_radius_m`、`run_tray.py` 與 `record.py` 的 `--target-radius` 可以只擺到比較近 |
| 淨空區       | 每張牌都有，擁有者決定：只給目標時，目標是唯一周圍空出來的牌，policy 可以靠這個找目標而不讀牌面。干擾牌和托盤都不能進任何一張牌的淨空區                                                                                                                                              |
| 淨空區的大小 | 兩個矩形的聯集，每邊再加 5 mm（擁有者指定）：夾取時手臂低於牌頂的 collider 在牌的座標系裡佔的範圍，加上傾斜的手指往下時往內掃過的範圍（低於牌頂的深度乘傾斜角的 tangent）；以及目標牌閉合時沿 x 往兩邊各橫移 4 mm 掃過的範圍                                                         |
| 依距離分段   | 第一個矩形依牌離 shoulder_pan 軸的距離每 2 cm 一段（`grasp.json` 的 `keep_out_by_distance_m`），半寬從 0.24 m 內的 34.9 × 6.2 mm 到最遠角落的 42.5 × 15.5 mm。全部取最大值會擠滿墊子；分段後 7 張 twos 牌在 1,000 個 seed 都擺得下                                                   |
| 為什麼算橫移 | 閉合時只有活動爪動，把牌推向固定爪（v0 留的 4 mm 間隙，PhysX 實測 3.3 mm）。第一版只算夾爪的投影，沿牌的 y 只有 6.2 mm，比牌的半長 14.5 mm 短，干擾牌可以貼著目標牌的短邊；PhysX 上 128 個回合有 3 個在閉合時帶動貼著的干擾牌超過 1 mm。加上橫移後 128 個全部成功                    |
| 托盤         | 夾取時指尖離底板 14.4 mm，托盤頂 16 mm，張開的夾爪會撞到托盤，所以托盤也在淨空區外                                                                                                                                                                                                   |

### 夾取搆得到的範圍

`tools/check_grasp.py` 量，寫進 `grasp.json`。

- 格點只取牌中心可能在的位置（離墊子每條邊至少半個牌寬），每 15° 一個 yaw；兩爪可以反過來夾，所以半圈就夠。
- 每個點、每個 yaw 找最少的傾斜：0° 到 30°，每 3° 一級（`grasp.TILTS`），腕部相機朝上，不行再反過來。夾取姿勢解得出、通過 `grasp.Clear`，再沿手指方向每 1 mm 往後退到 4 cm，整條都成立才算。
- `grasp.Clear`：手臂不低於墊子頂面、腕部相機比牌頂高 5 mm 以上、手臂離 `front_cam` 支架 1 cm 以上。
- 同一點常有好幾種構形，有些構形的 `wrist_flex` 卡在 95° 的限制上，退出時就超出。所以每一級傾斜先用隨機起點一個一個試，再像 policy 一樣一次用 128 個起點搜，任何一種構形退得出來就算。
- 取最近的失敗點再退一格，最多少算一格。
- 也檢查托盤：牌長邊沿凹槽長軸、兩個方向，從凹槽上方 2.5 cm 垂直放下都解得出；policy 依牌在手中的實際位置規劃放牌。

**為什麼斜著夾。** 手指朝下時，夾得到的只到離 shoulder_pan 軸約 0.27 m，抬得起來的只到 0.2439 m，墊子卻到 0.34 m。評估過兩個做法：降低抬升高度不夠；手指往外傾斜可以。五個關節的手臂只能在自己的垂直平面裡傾斜手指，所以只有牌的寬邊垂直於這個平面時，兩爪是水平閉合的，牌轉開時兩爪就跟著斜。Newton 上，只傾斜需要的角度時，0.27 到 0.34 m 的牌在任何 yaw 都夾得住、抬起並搬運；固定傾斜 20° 或 30° 時，轉開 30° 以上的牌大多掉了。手臂的平面也不是目標的方位角：夾取點離 `wrist_roll` 軸 7 mm，偏離平面 1.7° 就搆不到，所以 `ArmKinematics.solve_tilted` 逐題迭代平面。

**相機朝哪邊。** 先試腕部相機朝上，離牌最遠；牌的寬邊接近徑向時兩個方向的相機一樣高，朝上卻要求 `wrist_roll` 超過限制，第一版只試朝上，yaw 15° 的 50 個格點都失敗，所以兩個方向都試。

2026-10-11 的結果（10 mm 格點）：整塊墊子每個格點、每個 yaw 都夾得到，半徑 0.3413 m。0.24 m 內全部從正上方；越遠傾斜越多，0.24 到 0.26 m 最多 3°、0.28 到 0.30 m 12°、0.32 m 以外 24°。5,832 題裡，傾斜 0° 夾得到 3,265 題、12° 以內 5,215 題、24° 以內全部。手指朝下的第一版半徑是 0.2439 m，目標只能擺在墊子靠手臂的大約一半。

**IK 卡住的問題。** 量測一開始在 0.24 m 內零星有點夾不到，周圍都成功、單獨算又夾得到。查到最後是 Newton 1.6.0 的 IK：姿態殘差先算 `v_norm = sqrt(...)` 再算 `atan2(v_norm, …)`，姿態剛好完全對準時 `sqrt` 在零點的導數無限大，自動微分的 Jacobian 變成 NaN，之後同一次求解的每一步都被拒絕，關節就停在原地。逐毫米往上解路徑時，起點的姿態剛好完全對準，就會卡住；約每一萬個格點一次，和距離無關。有姿態目標的求解（`solve_pose`、`solve_tilted`）改用解析 Jacobian（Newton 的姿態目標有提供）後，零星的失敗全部消失，手指朝下的量測也從 70 分鐘降到 5 分鐘。只約束尖點位置的 IK（Reach 用的）維持自動微分。

### 托盤的 scripted policy

`scripted/tray_policy.py`，沿用 Reach 的 IK、前饋與 min-jerk 時間律，流程與數值照 v0 的 `pick_place`；`scripted/tray_bridge.py` 讀 env 的狀態、分兩次規劃。

| 項目     | 決定                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 夾取     | 張開夾爪（0.35 rad）在關節空間移到牌上、沿手指方向往後 4 cm 的點 → 平均 5 cm/s 沿手指方向進去 → 0.4 s 閉合到 -0.17 rad（以力矩上限夾緊）→ 停 0.2 s → 沿手指方向退 4 cm → 停 0.3 s；手指朝下時就是垂直上下                                                                                                                                                                                                                                                                                                  |
| 放牌     | 抬起後依牌在手中的實際位置重新規劃（v0 的做法，閉合時牌被推向固定爪）→ 移到凹槽上方 2.5 cm → 垂直下降到放好的高度再低 1.5 mm → 停 0.2 s → 0.3 s 張到 0.13 rad → 停 0.3 s → 垂直退回                                                                                                                                                                                                                                                                                                                        |
| 選姿勢   | 夾取從傾斜 0° 起每 3° 一級往上試，放牌只用 0°；每一級先試腕部相機朝上（手指朝下時朝外，v0：朝內時在托盤上方撞到肩部外殼），再試反過來。只取通過 `grasp.Clear`、而且整條直線路徑也成立並通過的解，再選關節空間最近的。128 個起點解出的姿勢大多是幾種構形的重複，所以每種構形（關節差 0.01 rad 內）只試一條路徑：全部都試時，一級傾斜不行就要逐點解 5,000 次以上，一個斜夾回合要規劃 24 到 41 s，改後 0.5 到 1.2 s，選到的傾斜相同。探測時只取第一個解，曾選到 `wrist_roll` -145° 的解，路徑走一步就超出限制 |
| 姿態 IK  | `ArmKinematics.solve_pose`、`solve_tilted`：Newton IK 加姿態目標、解析 Jacobian；姿態容差是讓離夾爪原點 0.1 m 的尖點移動 0.1 mm 的角度                                                                                                                                                                                                                                                                                                                                                                     |
| 亂數     | 夾取與放牌依序用同一條 policy 亂數流（和 Reach 相同的 spawn key），同一個 seed 可以重現                                                                                                                                                                                                                                                                                                                                                                                                                    |
| 驗收工具 | `tools/run_tray.py`：回合怎麼結束、抬升高度、牌在手中的位置、各傾斜角的夾取數、失敗回合當時在哪一段與被推動的牌；Newton 上加 `--pick-only` 只判定夾起，`--target-radius` 把目標放到更遠                                                                                                                                                                                                                                                                                                                    |

### 托盤的懸停擾動

`TrayPolicy(perturb=True)`，`record.py --task tray --perturb`、`run_tray.py --perturb`，預設關閉。用這種資料訓練的 pi0.5 在閉環時停在牌上方不往下夾（[pi0.5 DART 接著訓練](../../../experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md)），新的資料改用下一節的[修正示範](#托盤的修正示範detour)；這裡保留，用來重現 `tc-huang/mahjong_v1_tray07_twos_dart`。照 Reach 的[懸停擾動](#懸停擾動)（DART），只推兩個懸停點：它們是固定的姿勢，手臂被推到哪裡，標籤都指回原位；中間的移動照時間切換，不推。

學習的 policy 在閉環時的失敗是依據（[ACT 紀錄](../../../experiments/mahjong/v1_act_tray01_red_zh_hant.md)、[pi0.5 紀錄](../../../experiments/mahjong/v1_pi05_tray07_twos_zh_hant.md)）：pi0.5 的夾取點離牌的中位數 15 到 20 mm，ACT 200K 沒夾起的回合差 10 到 14 mm；pi0.5 出發後主要照 state 把記住的軌跡接下去（離線檢查：接近途中換畫面，預測只跟著動 36 %，ACT 60 %）。推開手臂讓 state 不再對得上記住的軌跡，只有看畫面才知道牌在哪。

| 項目       | 夾取前的懸停點（`PICK_PUSHES`）                                              | 放牌前的懸停點（`PLACE_PUSHES`）               |
| ---------- | ---------------------------------------------------------------------------- | ---------------------------------------------- |
| 位置       | 沿手指方向離牌 4 cm（`PICK_HOVER`），夾爪張開                                | 凹槽上方 2.5 cm（`PLACE_HOVER`），夾著牌       |
| 次數       | 1 到 2 次                                                                    | 0 到 1 次                                      |
| 水平       | 半常態分布 σ 8 mm、上限 25 mm，方向均勻                                      | σ 4 mm、上限 10 mm：凹槽每邊只比牌寬 3 到 5 mm |
| 往上       | 0 到 10 mm，不往下                                                           | 0 到 5 mm                                      |
| wrist_roll | 常態分布 σ 3°、上限 10°                                                      | σ 3°、上限 8°                                  |
| 時間       | 同 Reach：停 0 到 0.5 s、推出 0.4 到 1.0 s、停 0 到 0.3 s、回來 0.3 到 0.6 s | 同左                                           |

- **路線**：每 1 mm 解一次 IK，維持懸停時手指的傾斜角與夾爪橫跨牌的方向，不維持整個姿態：五軸手臂只能在自己的垂直面內傾斜，夾取點橫移時那個面會跟著轉，斜夾時固定姿態的路線大多解不出來（8 個回合裡，傾斜 6° 和 15° 的 3 個回合 30 次抽樣只成功 0 到 6 次；改後 9 到 25 次）。每個點都要通過 `grasp.Clear`、在關節限制內、相鄰兩點的關節差不超過 2°，且最低的碰撞體不比懸停時低。解不出來就重抽，16 次都不行就省略這一次。
- **標籤**：推動期間，`intended_actions` 是懸停姿勢，`actions` 是推動的目標，轉換器用前者。
- **亂數**：推動從回合的 policy 亂數流 spawn 出的子流抽，同一個 seed 的其他規劃和不推時完全相同（`test_mahjong_tray_plan.py` 逐步比對）。
- **驗證**：2026-10-12 本機 Docker（Newton，CPU），`run_tray.py --envs 4 --episodes 2 --start-offset-deg 5 --pick-only` 加不加 `--perturb` 都通過，牌在手中的位置相同（x −6.3 到 −5.2 mm）；放進凹槽要在 PhysX 上驗收（Newton 上牌會穿過凹槽）。PhysX：2026-10-12 RunPod RTX PRO 4500，`run_tray.py --envs 16 --episodes 8 --start-offset-deg 5 --perturb`，目標擺滿整塊墊子，128/128 成功、沒有推動別張牌；成功花 8.1 到 14.3 s（不推時 6.9 到 9.6 s，最快的回合也多了 1.2 s，每回合都推過），抬升 35.5 到 39.6 mm，牌在手中對規劃的夾取點 x −3.9 到 −2.9 mm，和不推時相同。

### 托盤的修正示範（detour）

`TrayPolicy(detour=True)`，`record.py --task tray --detour`、`run_tray.py --detour`，預設關閉，不能和 `--perturb` 同時用。取代上一節的懸停擾動：那份資料訓練的 pi0.5 找得到牌，卻停在牌上方不往下夾，檢討見 [pi0.5 DART 接著訓練的推動資料的檢討](../../../experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md#推動資料的檢討)。由那次的失敗訂出四個要求：

| 要求                                                                          | 懸停擾動違反的地方                 | 修正示範的做法                                                               |
| ----------------------------------------------------------------------------- | ---------------------------------- | ---------------------------------------------------------------------------- |
| R1：任何姿勢停住的時間都不超過 policy 重新預測的間隔（10 步），除非夾爪正在動 | 懸停點停 1 到 4 s，長短看不出來    | 不停：繞路後一個動作回到懸停點、繼續往下；整個計畫裡沒有一段超過 10 步的停止 |
| R2：每一步的標籤就是送給伺服機的目標                                          | 推動時標籤停在懸停姿勢，手臂卻在動 | 沒有外力推動，`intended` 等於 `taken`                                        |
| R3：往下夾要能從懸停點附近的姿勢開始，不是只有一個精確姿勢                    | 每次下降都從同一個懸停姿勢開始     | 從偏離懸停點的姿勢出發，經過懸停點時仍在移動                                 |
| R4：精確的部分要靠畫面，不能只靠關節狀態                                      | 沿固定軌跡，關節狀態就能決定下一步 | 偏離的方向和大小每回合隨機，要回到哪裡只有看牌在哪才知道                     |

做法：

| 項目       | 夾取前（`PICK_DETOUR_P`）                                                                        | 放牌前（`PLACE_DETOUR_P`）                                                |
| ---------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------- |
| 繞路的回合 | 70 %                                                                                             | 50 %                                                                      |
| 偏離       | 照 `PICK_PUSHES`：水平半常態 σ 8 mm、最多 25 mm，往上 0 到 10 mm，wrist_roll σ 3°、最多 10°      | 照 `PLACE_PUSHES`：σ 4 mm、最多 10 mm，往上 0 到 5 mm，wrist_roll 最多 8° |
| 動作       | 自由移動到偏離的姿勢，再以一個直線動作沿推動路線退回懸停點、接著沿手指方向下降到夾取點，中間不停 | 同左，接著放進凹槽                                                        |

- **路線**：偏離的姿勢和路線就是推動的路線（`push_path`）：每 1 mm 解一次 IK，維持手指的傾斜角與夾爪橫跨牌的方向，都通過 `grasp.Clear`、在關節限制內、相鄰兩點不超過 2°，而且最低的碰撞體不比懸停時低，所以不會碰到任何牌。PhysX 上這些推動 128/128 成功、沒有推動別張牌。
- **沒繞路的回合**和不加任何擾動時完全相同，最常見的仍是直接走到懸停點。
- **亂數**：繞路從回合的 policy 亂數流 spawn 出的子流抽，同一個 seed 的其他規劃和不繞路時完全相同（`test_mahjong_tray_plan.py` 比對）。
- **紀錄**：每個回合的 `plan/pick_detour` 記夾取前的偏離（x、y、z [m] 與 wrist_roll [rad]，沒繞路是 0），HDF5 的 `env_args` 記 `detour`。
- **驗證**：本機 Docker（Newton，CPU）`test_mahjong_tray_plan.py` 15 個測試全過，包括 R1 到 R3 的檢查。`run_tray.py --envs 8 --episodes 2 --start-offset-deg 5 --pick-only` 加不加 `--detour` 都通過：16/16 夾起、抬升 35.2 到 42.3 mm、牌在手中對規劃的夾取點 x −6.3 到 −5.2 mm，兩者相同；同一個回合（env 2 第 2 回合）兩者都在 transfer 時出事，是那個擺法在 Newton 上的問題（`outputs/v1_tray07/detour_check/`）。放進凹槽要在 PhysX 上驗收，待做。
- **資料檢查**：錄好的資料用 `src/data/hover_dwell.py --check` 檢查每回合最長的停留（不算結尾），超過 10 幀就不合格。

### 托盤的 DAgger（模擬）

`python -m env.mahjong.tools.dagger`：像 `serve.py` 一樣把托盤 task 交給 lerobot-eval 跑學習的 policy，遇到下面三種情況時改由 scripted policy 接手做完；回合成功的話，只錄接手之後的段落（HG-DAgger 的做法：只收專家介入的部分，不替 learner 走過的每一步都標專家動作，那樣每一步都要重新規劃）。依據是 [pi0.5 續練到 30K](../../../experiments/mahjong/v1_pi05_tray07_twos_detour_30k_zh_hant.md) 的失敗分析：碰牌幾乎都是夾錯牌，夾起後的逾時大多是牌斜卡在槽緣；scripted 示範從來沒示範過「走錯了怎麼改」。

| 規則（`dagger.py`） | 條件                                                                                                                                 | 依據                                                                                |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------- |
| `wrong_tile`        | 還沒夾起；夾取點最近的牌不是目標，橫向離它中心 15 mm 內（半個牌長）、高度在它中心上方 30 mm 內                                       | 手指尖約在中心上方 9 mm 碰到牌面；夾取從沿手指 40 mm 的懸停點下來，30 mm 時還沒碰到 |
| `stall`             | 第 270 步（9 s）還沒夾起                                                                                                             | scripted 夾取加放牌在 PhysX 上花 6.9 到 9.6 s，再加 1 s 停留，回合上限 20 s         |
| `misplace`          | 牌夾起、在手中，牌中心橫向離槽中心 30 mm 內，牌最低的角已低於托盤頂面上方 5 mm，而且牌的投影不在槽的輪廓內（照這樣放下會架在槽緣上） | 30K 夾起後逾時的 12 回合有 11 回合斜卡在槽緣                                        |

- **接手的規劃**（`scripted/takeover.py`，`TrayPolicy` 的子類別）：先往上抬，夾取點（放牌時是手中牌的中心）升到懸停點的高度；維持當下手指的傾斜角與夾爪的方向直直往上（`push_path`），做不到時（例如手指往內傾，`push_path` 的傾斜只往外）改解正上方最近的 IK 姿勢，以關節空間的短距離移動上去。抬起之後就是 `TrayPolicy.reset`（夾取）或 `TrayPolicy.place`（放牌）從那個姿勢的規劃，逐步和原本的規劃相同（`test_mahjong_tray_takeover.py` 比對）。抬升的 IK 用自己固定的亂數流，回合的亂數流照原樣交給 `reset`。
- **舊行為不變**：`TrayPolicy`、`serve.py`、`record.py` 都沒有改；DAgger 是新的子類別和新的工具。同樣 seed 的 plain 與 detour 規劃，改動前後的指紋相同（`outputs/plan_fingerprint.py`，未進版控）。
- **錄下的內容**：每回合從接手那步到結束，每步的觀測（關節角度、兩台相機）和送出的伺服機目標，格式和 `recording.py` 相同，`env_args` 另記 `dagger`（policy、評估參數、seed）；每個 demo 記 `takeover_rule`、`takeover_step`、`episode`。每 25 回合一個 HDF5 檔，有 `--root` 時邊錄邊用 `data.isaaclab_to_lerobot` 轉成 LeRobot 資料集，`--skip-frames 0`（從回合中間開始，沒有 reset 的殘影）。每個接手的回合在 `dagger.jsonl` 記規則、接手的步數和結果，結束時 `dagger_summary.json` 統計各規則接手、規劃失敗與成功的次數和規劃時間。
- **seed**：`--seed` 要和錄製（200 起）、評估（1,000,000）分開，例如 2,000,000。
- **驗證**：本機 Docker（Newton，CPU），`test_mahjong_dagger.py`（uv 環境，規則、寫檔與轉檔）、`test_mahjong_tray_takeover.py`、`test_mahjong_tray_dagger.py` 全過。整合測試裡讓 scripted 夾取去夾一張錯的牌代替 learner：第 67 步、夾取點在錯牌上方約 30 mm 時接手，抬到 40 mm 後改夾目標，夾取點離牌中心 0.1 mm、抬起 47 mm，規劃 2 s。放進凹槽和成功判定要在 PhysX 上驗收，待做。

### 托盤的驗收結果

**PhysX**：2026-10-11 在 RunPod 的 A40 上（`CLUSTER=isaaclab-tray skypilot/isaaclab/lab.sh`），`run_tray.py --envs 16 --episodes 4`。前四列是第一版：手指只朝下、目標在 0.2298 m 內、淨空區只給目標、IK 自動微分；後兩列是現在的版本，目標擺滿整塊墊子（`--target-radius 0.3413`）：

| 設定                    | 結果          | 成功花的時間 | 抬升            | 牌在手中，對規劃的夾取點（x / y / z）         |
| ----------------------- | ------------- | ------------ | --------------- | --------------------------------------------- |
| 淨空區只算夾爪，不偏移  | 62/64，推動 2 | 6.9 到 8.5 s | 38.8 到 39.6 mm | -3.4 / ±0.8 / -0.7 到 -0.1 mm                 |
| 淨空區只算夾爪，5° 偏移 | 63/64，推動 1 | 6.9 到 8.6 s | 38.8 到 39.8 mm | -3.4 / ±0.6 / -0.7 到 +0.2 mm                 |
| 加上橫移，不偏移        | 64/64         | 6.9 到 8.5 s | 38.8 到 39.7 mm | -3.4 / ±0.6 / -0.6 到 +0.2 mm                 |
| 加上橫移，5° 偏移       | 64/64         | 6.9 到 8.6 s | 38.9 到 39.8 mm | -3.4 / ±0.6 / -0.7 到 +0.2 mm                 |
| 整塊墊子，不偏移        | 64/64         | 6.9 到 9.7 s | 36.2 到 39.5 mm | -3.7 到 -2.4 / ±0.9 / -0.8 到 +0.4 mm         |
| 整塊墊子，5° 偏移       | 64/64         | 6.9 到 9.6 s | 34.7 到 39.5 mm | -3.7 到 -3.2 / -1.6 到 +0.8 / -2.9 到 +0.4 mm |

- 3 次推動都在閉合那一段，被推動的干擾牌貼著目標牌的短邊或角；加上橫移後消失，見[托盤的擺牌](#托盤的擺牌)。
- `pytest tests/test_mahjong_*.py --physics isaacsim_physx --device cuda:0`：232 個通過；失敗的 3 個中，entry point 的測試是雲端沒有安裝 `env` 套件（裝上後通過），另外 2 個是托盤 env 測試的 tensor 沒放到 GPU 上（修正後通過）。
- 整塊墊子的兩輪各有 27 個斜夾：3° 3 個、6° 9 個、9° 2 個、12° 5 個、15° 7 個、18° 1 個，斜夾之後的放牌也全部放好。
- 第一版開機約 1.5 小時，依過去的費率約 0.8 美元。
- 整塊墊子的兩輪每輪 320 s；第一次跑時規劃還沒加速，一輪 30 分鐘以上沒跑完就取消，見[托盤的 scripted policy](#托盤的-scripted-policy)的選姿勢。

**Newton**：本機 Docker（CPU），`--pick-only`，放牌照預期失敗，見下面的限制：

- 手指朝下，`run_tray.py --envs 4 --episodes 2`：8 個都夾起，抬升 40.8 到 42.3 mm，牌在手中 x 偏 -5.2 mm（MuJoCo-Warp 的接觸穿透比 PhysX 多約 2 mm）。
- 斜夾，`--envs 8 --episodes 4 --target-radius 0.3413`，目標擺滿整塊墊子：32 個都夾起並抬升 35.4 到 42.1 mm，14 個傾斜 3° 到 18°；牌在手中 x 偏 -6.3 到 -5.1 mm、z 在 ±1.8 mm 內。

### 托盤的限制

**Newton MuJoCo-Warp 上放不進托盤。** 夾爪碰到放在凹槽裡的牌時，牌會穿過凹槽底板、隱形 collider 和燈箱底板。和 v0 notes（[2026-10-01-sts3215-and-mjwarp.md](../lightbox/notes/2026-10-01-sts3215-and-mjwarp.md) 第 2 節）記錄、尚未解決的 MuJoCo-Warp 問題相同：直接把牌擺進凹槽放開時停在 11.45 mm（應為 11.5 mm），但夾爪放手、往上離開時就下沉；下壓量 -1.5 mm 或 0、張開 0.13 或 0.35 rad，結果都一樣，求解器緩衝區也沒溢位。所以本機 Newton 只驗證夾起與抬升，放牌的驗收、測試與錄製用 PhysX。

## 立牌 task

依指令從墊子上夾起指定的牌，立在墊子 +y 側（手臂的左邊、`front_cam` 畫面的右邊）外的立牌點上，以短邊著地，字面正立、朝向手臂。動作照 v0 的 `stand_tile`：先平放、再以靠手臂的底邊為支點翻起到傾斜 20° 放手，牌自己搖回直立。先只做 7 張牌、twos 牌面，和托盤 task 對齊；場景是 Reach 的，沒有托盤，也沒有牌架。實作在 `tasks/stand/`，擺牌、觀測、起始姿勢沿用 Reach 與托盤 task。目標可以擺在整塊墊子上、任何朝向：立牌的夾法夾不到的牌，先放到立牌點旁邊再重夾。

### 立牌的定義

| 項目    | 決定                                                                                                                                                                                              |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Task ID | `Mahjong-Stand7TwosFaces-SO101-v1`                                                                                                                                                                |
| 指令    | `Stand the {name} tile up.`，句型同托盤 task，只換牌名                                                                                                                                            |
| 時限    | 45 s：v0 Stand 是 30 s，但重夾的回合在 Newton 上最多花 34 s；不必重夾的回合 10 到 12 s                                                                                                            |
| 抓法    | 立牌的夾法照 v0：夾住牌的 22 mm 寬邊，只用夾爪沿牌 +x 閉合的方向，夾爪相機座那側沿著字面頂端；從正上方，夾在離牌中心往字面頂端 7 mm 處，指尖在牌底上方 2.4 mm。這個夾法夾不到時用托盤 task 的夾法 |
| 場景    | Reach 的場景，不放托盤和牌架                                                                                                                                                                      |
| 觀測    | 和 Reach 相同：六個關節、`front_cam`、`gripper_cam`、目標牌面編號                                                                                                                                 |

### 立牌的成功與失敗

| 條件     | 內容                                                                                                                                                                                                                                          |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 牌在手中 | 目標牌中心離兩種夾法的夾持位置任一個不到 11 mm（半個牌寬，同托盤 task）：立牌夾法的位置由 `check_stand_tile.py` 寫進 `stand.json`，托盤夾法的是 `grasp.json` 的。只看立牌夾法時，托盤夾法夾著的牌在 Newton 上偏 10 到 11 mm，搬運中就被判掉落 |
| 立好     | 照 v0 的 `tile_standing`：字面的上方向和垂直方向相差 10° 以內、牌面朝向 `shoulder_pan` 軸的偏差 20° 以內、中心離立牌點 2 cm 以內、高度誤差 2 mm 以內                                                                                          |
| 成功     | 立好而且不在手中，連續 1 s                                                                                                                                                                                                                    |
| 推動     | 干擾牌的四角位移超過 1 mm；目標牌本來就會被夾走，不算                                                                                                                                                                                         |
| 掉落     | 目標牌抬起過之後，不在手中、也不在立牌點的淨空區（`stand.json`）裡，連續 1 s，同托盤 task 的「不在凹槽」。scripted policy 會把牌放在淨空區裡再重夾，所以那裡不算；放手後在立牌點倒下的牌也在淨空區裡，回合會逾時                              |
| 逾時     | 45 s 內沒有成功或失敗                                                                                                                                                                                                                         |

### 立牌點

| 項目           | 決定                                                                                                                                                                                                                                                                       |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 位置           | 立起的牌中心離 `shoulder_pan` 軸 (0.135, 0.170) m，r = 0.2171 m；在燈箱底板上、墊子 +y 側外。擁有者選了這一側                                                                                                                                                              |
| 為什麼是這一圈 | 用 v1 的手臂模型逐點解 v0 的路徑（平放上方 4 cm、平放、每 1° 翻到 20°、上升）：只有離 pan 軸 0.214 到 0.222 m 的窄環整條解得出。近了翻不到 20°（托盤保留區只到 34° 到 68°，放手會倒平）；遠了平放時牌往外多伸約 3 cm，從正上方夾不到                                       |
| 為什麼在墊子外 | 墊子外的底板不必和墊子上的牌搶位置：`stand.json` 量到的淨空區只伸進墊子邊 1.2 mm                                                                                                                                                                                           |
| 離墊子邊       | 牌角離墊子側面至少 5.4 mm（立起後往手臂偏 0 到 3 mm、朝向偏 ±5° 時的最壞情況）。原本的 (0.145, 0.165) m 只差約 1 mm，Newton 上立起的牌碰到墊子側面時，會一直搖、慢慢轉，最多轉了 43°                                                                                       |
| 畫面           | 立著的牌在 `front_cam` 畫面右緣內 4.6 px；字面朝手臂，`front_cam` 拍到的是牌背，字面只有 `gripper_cam` 拍得到                                                                                                                                                              |
| 淨空區         | `tools/check_stand_tile.py` 用 policy 純運動學地規劃 64 個回合（目標在整塊墊子上、任何朝向；夾爪閉合後牌跟著夾爪，放開時就地平放），把第一次夾取之後手臂低於墊上牌頂的部分、牌平放與立起的輪廓聯集起來，每邊加 5 mm，寫進 `stand.json`：44.5 cm²，其中 0.15 cm² 在墊子邊上 |

為什麼字面朝手臂：翻起時夾爪在牌靠手臂那側，反方向翻不到。之後的牌架 task 從上面夾住立著的牌（固定爪貼牌面），轉向放進牌架；2026-10-12 先量過從上面夾在這個立牌點的情況：位置偏 ±5 mm、朝向偏 ±10° 內，運動學上 45/45、Newton 物理上 8/8 夾得起並抬起 4 cm；量測腳本沒有進 repo，牌架 task 會再正式驗證。

### 立牌的擺牌

沿用托盤 task 的擺牌，`stand.json` 的淨空區取代托盤的輪廓：

| 項目       | 決定                                                                                                                                  |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| 目標的範圍 | 整塊墊子：四角都在 `grasp.json` 的夾取半徑內，同托盤 task（`StandSpec.target_radius_m` 預設 None）；yaw 在 360° 內均勻                |
| 淨空區     | 每張牌都有，同托盤 task（`sampling.rooms`）。立牌的夾法比托盤深 5 mm、沿牌的 y 偏 7 mm，夾爪的投影仍在矩形的半高（牌的半長加 5 mm）內 |
| 立牌點     | 牌和每張牌的淨空區都不進 `stand.json` 的淨空區                                                                                        |

### 立牌的 scripted policy

`scripted/stand_policy.py`，沿用托盤 policy 的 IK、前饋、min-jerk 與直線移動，流程與數值照 v0 的 `stand_tile`；`scripted/stand_bridge.py` 讀 env 的狀態，每一段開始時依當下的狀態規劃。

| 段落 | 內容                                                                                                                                                                                                                                                                                                                                                                                                         |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 夾取 | 先試立牌的夾法，夾不到時用托盤 policy 的夾法（傾斜 0° 到 30° 中最少的、夾爪兩個方向都可以）。張開夾爪在關節空間移到牌上方 → 沿手指方向進去 → 閉合 → 退出 4 cm；牌中心離夾持位置超過 10 mm（v0 的 `GRASP_TOLERANCE`）就張開、上升、再夾，最多夾 2 次                                                                                                                                                          |
| 平放 | 立牌夾法夾著的牌：依牌在手中的實際位置，搬到立牌點上方（離墊子 9、7、5 cm 中搆得到的最高處）→ 垂直放下，牌平放、最低的邊離底板 1 mm、靠手臂的底邊在立起後牌面的位置、字面頂端朝外                                                                                                                                                                                                                            |
| 重夾 | 托盤夾法夾著的牌：搬到同一個平放位置放下、張到 0.13 rad（托盤 policy 放進凹槽的值）、沿手指方向退出。夾爪接近垂直（5° 內）時，放成平放需要的朝向，轉不到就差 90° 或 180°；斜著夾的牌照夾起時的傾斜放下，牌就是平的，朝向由手臂的平面決定（`ArmKinematics.solve_turned`）。之後只要牌的位置或朝向差平放的超過 5 mm 或 5°，就從正上方夾起、轉過來再放，最多 3 次；對了之後用立牌的夾法夾起、抬高，照上一列平放 |
| 翻起 | 以平放的牌實際的近端底邊為支點，2.5 s 翻到往外傾斜 20°；手指在手臂自己的平面裡往外傾，平面跟著 pan 轉（`solve_tilted`），每 1° 一個姿勢。翻完比 20° 多傾 4° 以上（牌在夾爪裡轉了），就把差的角度補翻回來，同 v0                                                                                                                                                                                              |
| 放手 | 0.6 s 把夾爪張到 0.10 rad（v0：再快、再開，活動爪會拖動牌），等 0.5 s 讓牌搖回直立                                                                                                                                                                                                                                                                                                                           |
| 離開 | 直接轉到零點姿勢（手指往外、往上越過牌），再回休息姿勢                                                                                                                                                                                                                                                                                                                                                       |

和 v0 不同的地方：

- **重夾都在立牌點旁邊。** v0 遇到手腕轉不到的牌，是在牌原來的位置夾起、轉 90° 放回再夾；這裡一律放到平放位置，那裡在淨空區內、沒有別的牌，斜夾的遠處牌也一樣處理。
- **重夾後先抬高再平放，不在底板上直接翻起。** MuJoCo-Warp 上夾爪放開後碰到的牌會陷進底板（[托盤的限制](#托盤的限制)的同一個問題）：放下的牌陷 1 到 3.4 mm，直接夾住翻起的 6 個回合有 3 個放手後倒平；夾起抬高再平放，牌被拉回原高度，16 回合裡沒有一個倒。
- **放手後不側移。** v0 放手後先讓夾爪往側邊離開固定爪 5 mm 再上升；這裡夾爪只張到 0.10 rad，側移時活動爪刮到牌：Newton 上 16 個起點，側移 5 mm 有 1 個倒下、其他朝向偏 6° 到 18°，側移 1.5 mm 有 1 個轉了 31°；直接轉到零點姿勢全部立起、朝向偏 1° 到 4°。
- **放下後沿手指方向退出。** 斜著的夾爪垂直上升時勾到牌邊，把牌翻成牌面朝下。
- **每段從上一段送出的目標接下去**，不從量到的關節角度：伺服在重力下停在目標前，從量到的角度開始會讓目標在段落交界跳一下。
- **規劃失敗就停住並記下原因**（`StandPolicy.failures`），`run_stand.py` 印出來。

### 立牌的驗收結果

**Newton**：2026-10-12 本機 Docker（CPU），干擾牌照常擺在墊子上。

目標擺在整塊墊子、任何朝向：

| 指令                                          | 結果                                                                                                                                                                                                        |
| --------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run_stand.py --envs 8 --episodes 2`          | 15/16 成功；1 個斜夾的牌放下時翻成牌面朝下，之後夾不起來而逾時                                                                                                                                              |
| `run_stand.py --envs 8 --episodes 8 --seed 1` | 63/64 成功，10.2 到 34.0 s；傾斜 0.0° 到 0.2°，牌面朝向偏 -1.7° 到 +1.8°，離立牌點 0.6 到 2.3 mm，高度 -0.60 到 -0.04 mm；約束列數峰值 886；沒有推動。1 個放下後陷進底板、偏 23 mm，重夾 3 次仍沒對上而逾時 |
| `check_stand_tile.py`                         | 64 個代表性回合都規劃得出來：23 個不必重夾（4 段動作），19 個重夾一次（6 段），22 個斜夾後重夾兩次（8 段）；和 `stand.json` 相同                                                                            |
| `pytest`                                      | Isaac Lab 環境的立牌、註冊、夾取運動學與托盤規劃測試 86 個通過；uv 環境 175 個通過                                                                                                                          |

兩次失敗都出在放下的牌被夾爪碰到之後：MuJoCo-Warp 的下沉，或牌在夾爪裡轉動。PhysX 上要另外量。

第一版（目標只擺在 0.235 m 內、+x 不朝回手臂，不必重夾）：`--envs 8 --episodes 2` 16/16，`--envs 8 --episodes 8 --seed 1` 64/64，10.2 到 12.1 s。

牌面朝向偏約 -1.6°，應該是因為手臂的平面不經過 pan 軸、翻起時牌跟著平面轉，沒有另外驗證。立起後中心比立牌點往手臂偏約 2 mm，和 v0 記錄的「搖回直立時往手臂靠約 5 mm」同方向。

### 立牌的限制

- **PhysX 還沒跑過。** Newton 上立著的牌要靠[牌的接觸參數](#牌的接觸參數)才停得住，放下的牌被夾爪碰到會下沉；PhysX 的接觸行為不同（v0 在 PhysX 上看到搖回時轉約 6°），錄資料前要在雲端 PhysX 上驗收。
- **Newton 上重夾的回合約 2 % 失敗**，見上面的驗收結果。
- **還沒接上錄製。** `tools/record.py` 目前只錄 Reach 與托盤 task。
- **立牌點貼著畫面右緣**（4.6 px），實機相機擺偏一點就會切到。

## 錄製

用 scripted policy 錄示範資料，每個 N 一個 LeRobot 資料集。LeRobot 0.6.1 要求 `torch<2.12.0`、`numpy<2.3.0`，Isaac Lab 的環境是 torch 2.12.0、numpy 2.5.1，兩者裝不進同一個環境（見[依賴衝突](../../../README_zh_hant.md#lerobot-與-isaac-lab-的依賴衝突)），所以分兩段：Isaac Lab 的 recorder 寫 HDF5，repository 的 uv 環境用 `src/data/isaaclab_to_lerobot.py` 轉成 LeRobot。

```bash
python -m env.mahjong.tools.record --num-tiles 1 5 17 --episodes 1000 --chunk 100 \
  --envs 20 --root dataset/mahjong_v1 --physics isaacsim_physx --device cuda:0
```

起始偏移與懸停擾動預設關閉，用 `--start-offset-deg` 和 `--perturb` 打開，例如 twos 牌面：

```bash
python -m env.mahjong.tools.record --num-tiles 7 --faces twos --episodes 1000 \
  --start-offset-deg 5 --perturb --envs 20 --root dataset/mahjong_v1 \
  --physics isaacsim_physx --device cuda:0
```

托盤 task 用 `--task tray`，錄 Tray7TwosFaces 到 `tray07_twos`，分檔、續錄與轉換都和 Reach 相同，指令用托盤 task 的句子。MuJoCo-Warp 上放不進托盤、沒有回合成功，所以只在 PhysX 上錄。第一批資料用 5° 起始偏移，不加擾動、不加重試（擁有者決定）：Reach 裡擾動讓走向目標的片段少了一半，對辨認牌面有沒有幫助還在量。

```bash
python -m env.mahjong.tools.record --task tray --episodes 1000 --start-offset-deg 5 \
  --envs 20 --root dataset/mahjong_v1 --physics isaacsim_physx --device cuda:0
```

2026-10-11 在 RunPod 的 A40 上端到端驗證：`--episodes 20 --chunk 20 --envs 20 --start-offset-deg 5`，目標擺滿整塊墊子，20 個回合全部成功；建 env 13 s、規劃 115 s、step 131 s，HDF5 8.7 GB（每回合約 240 個 frame，約是 Reach 的 3 倍），轉換約 3.6 分鐘，資料集 115 MB。LeRobot 讀回 20 個回合、4,745 個 frame，7 種指令句都對。規劃每回合約 5.8 s，本機只要 0.1 到 1.2 s（pod 的 CPU 和別人共用），佔一半時間。

托盤 task 用 `--faces` 選：`twos` 是 Tray7TwosFaces（預設），`red` 是只擺一張紅中的 Tray1RedFaces，給 policy 先學夾放的動作、不必認牌。兩個資料集都公開在 HF Hub（CC BY-SA 4.0），都在 2026-10-12 重錄過：

| 資料集                                                                                               | 回合、frame    | 錄製                                                           | 每 100 回合 |
| ---------------------------------------------------------------------------------------------------- | -------------- | -------------------------------------------------------------- | ----------- |
| [`tc-huang/mahjong_v1_tray07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos) | 1,000、230,373 | RTX 3090，`--parallel 1 --envs 16 --chunk 50 --skip-frames 10` | 約 19 分鐘  |
| [`tc-huang/mahjong_v1_tray01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray01_red)   | 500、114,451   | A40，`--parallel 2 --envs 20 --chunk 25 --skip-frames 10`      | 約 21 分鐘  |

- 兩者都是整塊墊子、5° 起始偏移、不加擾動與重試，每回合丟掉開頭 10 個 frame；1,000 與 500 個回合都沒有失敗的。轉換後每支影片的長度都和資料一致。RTX 記憶體不夠時畫面會停在舊的一幀、回合卻照樣成功（[twos DART 的錄製紀錄](../../../experiments/mahjong/v1_reach07_twos_dart_record_zh_hant.md)），所以另外檢查了兩件事：錄製的 log 沒有 `Out of GPU memory`（紅中的 log 中途斷線，缺約 10 分鐘）；抽每回合第一、中間、最後一幀算亮度統計，tray07_twos 沒有回合偏離，紅中有 6 個回合偏離超過 4 個標準差，逐一看過都是牌擺在靠近手臂處的正常畫面。
- 加[懸停擾動](#托盤的懸停擾動)的 [`tc-huang/mahjong_v1_tray07_twos_dart`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_dart)：1,000 回合、318,191 個 frame，2026-10-12 兩台 RTX PRO 4500 各錄 500 回合（`--perturb --parallel 1 --envs 16 --chunk 25 --skip-frames 10`）後合併，兩半也各自公開；seed、驗收、合併檢查見[錄製紀錄](../../../experiments/mahjong/v1_tray07_twos_dart_record_zh_hant.md)。
- 第一版（2026-10-11）：tray07_twos 沒有丟開頭的 frame；紅中用 streaming 轉換，22 支回合影片少了 1 到 4 個 frame，見下面的轉換。兩個都已覆蓋。
- **GPU 記憶體**：同一個 Kit session 連錄第二個 40 env 的 chunk 時，A40 的 44 GB 用完，因為前一個 env 關掉後記憶體沒有還回來。所以 `record.py` 讓每個 chunk 在自己的 process 錄。
- **磁碟**：托盤 task 50 回合的 chunk 約 22 GB。轉換完的檔案原本要等下一個 chunk 錄完才刪，現在一轉完就刪。`--parallel 2` 時，磁碟上同時有兩個錄製中、一個錄好在等、一個轉換中的檔案；Isaac Lab 與 uv cache 先佔了 57 GB，50 回合的 chunk 會塞滿 150 GB，所以紅中用 25 回合。開機後先 `uv cache clean` 可以再空出約 37 GB。
- **`--parallel 2`**：一個 process 規劃時另一個在模擬。A40 上兩個 process 各 20 個 env，GPU 記憶體用到 45 / 46 GB，再多會 OOM。改回 PNG 轉換後，轉換變成瓶頸（每 25 回合 4 到 5 分鐘），整體和 RTX 3090 上一個 process 差不多。
- **轉換**：曾經改成把 frame 直接送進影片編碼器（LeRobot 的 `streaming_encoding`），一個回合快 2.4 倍，比對了 1 個回合的畫面完全相同。但它的佇列滿了就丟 frame（給實機相機用，相機不能等），錄製時 CPU 一忙就掉了，ACT 訓練到 11,000 步讀影片超出檔尾才發現。已改回寫 PNG，轉換結束時也會檢查每台相機每個回合的影片長度，不一致就失敗。
- **開頭的殘影**：RTX 在 reset 後幾個 frame 還留著上一回合的牌，約 10 個 frame 才淡掉。在 A40 上手臂不動時量過：reset 後重新渲染 10 次和 3 次的畫面完全一樣；DLAA 和預設差不多；FXAA 不留歷史，但每個 frame 都是雜訊，和收斂的畫面差 12.5，預設最多差 1.0。所以改在轉換時用 `--skip-frames 10` 丟掉每回合開頭 10 個 frame（0.33 s）。紅中只有一張牌，殘影會標出上一回合目標的位置，所以先修再錄。

| 項目     | 決定                                                                                                                                                                  |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 中間格式 | Isaac Lab recorder 的 HDF5：保留每步的完整場景狀態，可以重轉、重現或之後補渲染；v0 實測匯出只佔每批約 6 %，主要時間在渲染                                             |
| 壓縮     | 關閉：Isaac Lab 的 gzip 只用一個核心，比模擬還慢；轉完就刪                                                                                                            |
| 轉換器   | 沿用 `isaaclab_to_lerobot.py`，不另寫：v1 的檔案照它讀的格式寫，30 Hz 控制時 stride 為 1，每個回合的指令由 `target` 查 `instructions`                                 |
| 資料集   | 每個 N 一個，`<root>/reach<NN>`，repo id `local/<root 名稱>_reach<NN>`                                                                                                |
| 分檔     | 每 `--chunk` 個成功回合一個檔案（預設 100，約 15 GB），每個 chunk 重建 env、seed 為 `--seed` 加 chunk 編號；轉換和下一個 chunk 的錄製同時進行，磁碟上最多約兩個 chunk |
| 續錄     | 重跑同一個指令：從 `ceil(資料集回合數 / chunk)` 號的 chunk 接著錄；中斷在一半的 chunk 整個跳過，不重錄同一個 seed，避免重複的回合                                     |
| 失敗回合 | 寫進旁邊的 `<name>_failed.hdf5` 供除錯，不轉換；沒有失敗時刪掉空檔。一個 chunk 失敗超過 10 % 就停止，驗收時 policy 全部成功，超過代表有東西壞了                       |
| 共用種子 | 每個 N 用同一組 seed，同一個 seed 的目標牌與兩個高度不隨 N 改變；各 N 是不同的資料集，所以不影響；要合併時再換 seed                                                   |

每個回合在 HDF5 裡的內容（`recording.py`）：

| 欄位                                        | 每步或每回合 | 內容                                                                |
| ------------------------------------------- | ------------ | ------------------------------------------------------------------- |
| `obs/joint_pos`                             | 每步         | 送出 action 時的六個關節角度，`SO101_JOINTS` 的順序                 |
| `obs/front_cam`、`obs/gripper_cam`          | 每步         | RGB，uint8                                                          |
| `actions`                                   | 每步         | 送出的伺服目標，含前饋補償，和實機要送的一致；懸停擾動時含擾動      |
| `intended_actions`                          | 每步         | 示範原本的目標，也就是訓練的標籤；沒有擾動時和 `actions` 相同       |
| `states`、`initial_state`                   | 每步、每回合 | Isaac Lab 的場景狀態                                                |
| `target`                                    | 每回合       | 目標牌面在 `faces()` 的編號，也是 `env_args["instructions"]` 的索引 |
| `episode`                                   | 每回合       | `(seed, env, 回合)`，擺牌亂數流的編號                               |
| `plan/waypoint_height`、`plan/hover_height` | 每回合       | policy 抽到的兩個高度 [m]                                           |
| `plan/grasp_tilt`                           | 每回合       | 托盤 task：夾取時手指的傾斜 [rad]                                   |
| attr `success`                              | 每回合       | 取自 task 的 `success` termination                                  |

檔案的 `env_args` 記 `sim_args`、`fps`、`joint_names`、`joint_range`（夾爪換算成 LeRobot 0 到 100 用）、`cameras`、`instructions`、`num_tiles`、`seed`、`physics`，以及 `start_offset_deg`、`perturb`；托盤 task 另記 `target_radius_m`。

`record.py` 每個 chunk 印出耗時分配：建 env、規劃、step（模擬、渲染、匯出）、等上一個轉換。2026-10-07 在 RunPod 的 A40 上（PhysX、RTX），每個 chunk 20 回合：

| 設定                                 | 建 env     | 規劃         | step       | 等轉換 |
| ------------------------------------ | ---------- | ------------ | ---------- | ------ |
| N = 1、17，20 個 env，逐點解下降路徑 | 15 到 25 s | 471 到 496 s | 37 到 44 s | 0 s    |
| N = 17，40 個 env，逐點解下降路徑    | 30 到 34 s | 642 到 656 s | 54 到 55 s | 0 s    |
| N = 1、17，20 個 env，批次解下降路徑 | 17 s       | 41 到 50 s   | 42 到 48 s | 0 s    |

- 逐點解時規劃佔約 88 %；改成批次解後規劃少了約 11 倍，和 step 差不多，一個 chunk 從約 530 s 降到約 100 s。
- env 加倍，step 只多約 1.3 倍，多開 env 比較划算；規劃一回合接一回合做，時間和回合數成正比。
- 轉換在下一個 chunk 錄完前就做完，不是瓶頸。
- 牌從 1 張到 17 張，規劃與 step 都只多幾個百分點。
- 一個 chunk 湊滿成功回合就結束，其他 env 已經規劃好的回合會丟掉；chunk 越大，丟掉的比例越小。

本機 Docker（Newton，CPU）只用來驗證流程：CPU 上相機算圖佔大部分，數字不能套到 GPU。

## 程式架構

### 原則

1. **純邏輯和模擬器分開**：牌面資料、抽樣、成功判定寫成純 Python 加 torch，不 import Isaac Lab 和 `pxr`，在 uv 環境就能測。v0 的判定在 numpy 和 torch 各寫一份，抽樣要另外開 Newton `Sim`，這樣拆開之後只剩一份。
2. **env 自己負責重設**：擺牌是 Isaac Lab 的 reset 事件，不由外部 runner 決定。
3. **資料單向流動**：建置腳本產生資產和幾何資料 → 純邏輯讀取 → Isaac Lab 綁定 → runner。
4. **有權威、可靠的現成工具就不自己實作**：例如 IK 用 Newton 的 `newton.ik.IKSolver`（批次、可指定連桿上的點、可加權姿態、有關節極限）和 Isaac Lab 的 `DifferentialIKController`（Isaac Lab 自己的 SO-101 疊方塊 task 就用它處理五軸手臂），不沿用 v0 自己寫的 IK。每個階段動手前先查現成工具。
5. **每個參數都有出處**：實測、規格、擁有者提供、校正、文獻、工具預設，或寫明是估計值與數值設定；沒有依據就不設定，改用工具的預設值。全部列在[參數來源](#參數來源)。

### 檔案結構

```
assets/scenes/mahjong/                 # generated, do not edit by hand
  env.usda                             # light box and tube, pad, front_cam
  so101.usda                           # the shared arm, its jaws without friction of their own
  tiles/<face>.usda                    # 42 faces, box colliders, no friction of their own, MuJoCo contact parameters
  layout.json                          # arm pose and servo, jaw tip, pan axis, pad, tray zone, parking slots, cameras
  reach.json                           # the radius the jaw tip reaches, measured by check_reach.py
  grasp.json                           # where a top-down grasp lifts a tile, and the room it needs, by check_grasp.py
  stand.json                           # the stand spot, the room its motions keep, the stand grasp's held center, by check_stand_tile.py
  tray.usda                            # v0's rect pocket tray, no friction of its own, spawned by the tray task only
scripts/mahjong/
  build_scene.py                       # PEP 723, usd-core: writes assets/scenes/mahjong
  check_scene.py                       # checks what build_scene.py wrote
  scene/                               # usd, light_box, arm, pad, front_camera, parking, tiles, tray
src/env/mahjong/
  assets/
    __init__.py                        # MAHJONG_ASSETS_DIR, SO101_JOINTS, SO101_REST_DEG
    so101.py                           # SO101_CFG: our arm USD, wrist camera, servo-fitted drives, damping once per engine
  faces.py                             # pure: 42 face IDs, MCR names, physical counts
  layout.py                            # pure: reads layout.json
  recording.py                         # Isaac Lab: what a recorded episode and its HDF5 file hold
  dagger.py                            # when the scripted policy takes a tray episode over; writing what it did
  scene_cfg.py                         # Isaac Lab: env.usda, arm, front_cam, gripper_cam, tiles; physics presets
  scripted/
    __init__.py
    kinematics.py                      # Newton IK for the jaw tip, or a gripper point with the gripper turned
    grasp.py                           # where a top-down grasp holds a tile in the gripper's frame
    feedforward.py                     # servo goals that add the planned move's inverse dynamics and friction back
    trajectory.py                      # pure: minimum-jerk moves along joint-space paths, one sample per control step
    perturbation.py                    # pure: pushes off the hover and their timeline, for DART-style demonstrations
    reach_policy.py                    # the plan: a free move, a straight descent, pushes off the hover; on the arm's own models
    bridge.py                          # Isaac Lab: what the policy reads of an episode, replanning
    rollout.py                         # Isaac Lab: steps an env with the policy, episode after episode
    tray_policy.py                     # the tray plan: grasp, lift, then the place from where the tile sits in the hand
    tray_bridge.py                     # Isaac Lab: what the tray policy reads, its two plans, its rollout
    takeover.py                        # the tray policy taking over from wherever a learned one left the arm
    stand_policy.py                    # the stand plan: pick, set down and regrasp, lay down, tip up, leave; each from the env's state
    stand_bridge.py                    # Isaac Lab: what the stand policy reads, segment by segment, its rollout
  tasks/
    __init__.py                        # loaded by the isaaclab.tasks entry point
    reach/
      __init__.py
      spec.py                          # pure: ReachSpec
      sampling.py                      # pure: target first, then decoys
      success.py                       # pure torch: face, height band, corner shift, dwell
      instruction.py                   # pure: "Point at the {name} tile."
      reach_env_cfg.py                 # Isaac Lab: observations, events, terminations; actions come from config/<arm>
      mdp/
        __init__.py                    # lazy_export(), as Isaac Lab's tasks do
        __init__.pyi                   # isaaclab.envs.mdp plus the terms below
        events.py                      # reset: sample, place tiles, park the rest
        observations.py                # target face ID
        terminations.py                # success and failure, wrapping success.py
      config/
        __init__.py
        so101/
          __init__.py                  # gym.register Mahjong-Reach{N}-SO101-v1
          joint_pos_env_cfg.py         # absolute joint position actions, a config class per N
    tray/
      spec.py                          # pure: TraySpec
      sampling.py                      # pure: the reach sampler with room kept around the target
      success.py                       # pure torch: seated in the pocket and let go, pushed, dropped
      instruction.py                   # pure: "Pick up the {name} tile and place it in the tray."
      tray_env_cfg.py                  # Isaac Lab: the reach task's scene with the tray, its terminations
      mdp/                             # lay_out with the tray's sampler, tray_outcome
      config/so101/                    # gym.register Mahjong-Tray7TwosFaces-SO101-v1
    stand/
      spec.py                          # pure: StandSpec, the stand spot
      sampling.py                      # pure: the tray sampler with the stand spot's room
      success.py                       # pure torch: standing at the spot out of the hand, pushed, dropped
      instruction.py                   # pure: "Stand the {name} tile up."
      stand_env_cfg.py                 # Isaac Lab: the reach task's scene, no tray, its terminations
      mdp/                             # lay_out with the stand sampler, stand_outcome
      config/so101/                    # gym.register Mahjong-Stand7TwosFaces-SO101-v1
  tools/
    check_reach.py                     # Isaac Lab env: measures and checks reach.json with scripted.kinematics
    check_stand.py                     # Isaac Lab env: the planned arm against the front_cam stand in layout.json
    check_grasp.py                     # Isaac Lab env: measures and checks grasp.json
    run_tray.py                        # acceptance: the tray policy's episodes, its lifts and failures
    check_stand_tile.py                # Isaac Lab env: measures and checks stand.json with the stand policy
    run_stand.py                       # acceptance: the stand policy's episodes, how each tile stood
    runtime.py                         # pick the engine, start Kit when PhysX needs it
    smoke.py                           # acceptance: every task holds still for an episode
    run_scripted.py                    # acceptance: the scripted policy succeeds at every N
    record.py                          # a LeRobot dataset per N: HDF5 chunks, converted in the uv environment
    dagger.py                          # serve.py with the scripted policy taking over; records what it did
tests/
  conftest.py                          # --physics and --device for the Isaac Lab tests
  test_mahjong_isolation.py  test_mahjong_faces.py  test_mahjong_layout.py
  test_mahjong_reach_spec.py  test_mahjong_reach_sampling.py  test_mahjong_reach_success.py
  test_mahjong_registration.py         # the Isaac Lab half skips without it
  test_mahjong_so101.py                # Isaac Lab only: the arm's config
  test_mahjong_check_reach.py          # Isaac Lab only: reach.json still holds
  test_mahjong_feedforward.py          # Isaac Lab only: the tip holds its target with the feedforward
  test_mahjong_scripted_trajectory.py  # pure: minimum-jerk moves
  test_mahjong_perturbation.py         # pure: the pushes' ranges and timeline
  test_mahjong_scripted_plan.py        # Newton only: plans keep the descent straight, pushes above the hover, labels unpushed
  test_mahjong_scripted.py             # Isaac Lab only: the policy succeeds in Reach3, also started off rest and pushed
  test_mahjong_scene.py                # Isaac Lab only: settling, solver buffers, jaw tip, cameras
  test_mahjong_reach_env.py            # Isaac Lab only: reset, extras, observations, push
  test_mahjong_recording.py            # Isaac Lab only: a recorded episode's file
  test_mahjong_dagger.py               # pure: the takeover rules, the written files, their conversion
  test_mahjong_tray_takeover.py        # Newton only: the rise, then the tray policy's own plans
  test_mahjong_tray_dagger.py          # Isaac Lab only: a wrong pick taken over, the target picked, the file
  test_mahjong_record.py               # Isaac Lab only: which chunks a dataset still needs
  test_mahjong_tray_sampling.py  test_mahjong_tray_success.py  # uv: the tray task's layout and verdicts
  test_mahjong_grasp_kinematics.py     # Newton only: the turned gripper's IK
  test_mahjong_tray_plan.py            # Newton only: straight descents, the place over the pocket
  test_mahjong_tray_env.py             # Isaac Lab only: reset, success, drop, push
  test_mahjong_stand_sampling.py  test_mahjong_stand_success.py  # uv: the stand task's layout and verdicts
  test_mahjong_stand_plan.py           # Newton only: whole episodes planned, laid flat at the spot, tipped to 20 degrees
  test_mahjong_stand_env.py            # Isaac Lab only: reset, success, drop, push
  test_isaaclab_to_lerobot.py          # uv: the converter, a 30 Hz file without policy_active among them
```

測試照 repo 的慣例直接放在 `tests/`，加上 `mahjong_` 前綴。`test_mahjong_isolation.py` 在乾淨的子行程 import 純邏輯模組，檢查 `isaaclab`、`isaacsim`、`pxr`、`newton`、`warp`、`env.lightbox` 都不在 `sys.modules` 裡。

### 參數來源

類別：**實物**（量測或擁有者提供的實物尺寸）、**規格**（廠商資料）、**校正**（本專案量測）、**擬合**（實測資料擬合的模型）、**規則**（麻將規則）、**文獻**、**預設**（工具的預設值）、**決定**（為了需求選的值，寫明理由）、**估計**（沒有量測，待量測）、**數值**（只影響計算或外觀的設定）。

| 參數                                                                             | 值                                                                                                                                   | 類別       | 出處                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 燈箱外尺寸、板厚                                                                 | 90 × 55 × 61 cm、5 mm                                                                                                                | 實物       | 實機燈箱（`experiments/mahjong` 的實體擺設）                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 泡棉墊尺寸                                                                       | A4（210 × 297 mm）、2 mm                                                                                                             | 實物       | 實機泡棉墊                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| 牌的尺寸、質量                                                                   | 22 × 29 × 17 mm、20 g                                                                                                                | 實物       | `assets/objects/mahjong/metadata.json`，實際量測、秤重                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 燈管長度、照度、色溫範圍、功率                                                   | 90 cm、2,820 lux @ 0.5 m 與 6,500 K、2,700 至 6,500 K、20 W                                                                          | 實物、規格 | 擁有者提供；Ulanzi UA20 的商品資料                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| 燈管色溫                                                                         | 6,500 K                                                                                                                              | 決定       | 燈管最冷的設定，最接近 sRGB 的 D65 白點                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| 燈管直徑                                                                         | 9 cm                                                                                                                                 | 估計       | 從 Ulanzi 商品照片估計                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 燈管亮度                                                                         | 由照度換算                                                                                                                           | 數值       | 2,820 lux @ 0.5 m 對 90 × 9 cm 發光面的數值積分（400 格）                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| C920 焦距                                                                        | 3.67 mm                                                                                                                              | 規格       | Logitech                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| C920 垂直視角                                                                    | 42.36°                                                                                                                               | 校正       | `scripts/real/calibrate_camera.py`，640 × 480，fy 619.4 px                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| front_cam 位置與朝向                                                             | 離 shoulder_pan 軸 (0.374, 0, 0.31) m，看向 (0.216, 0, 0) m，往下 63°                                                                | 決定       | 擁有者的優先順序：整塊墊子入鏡、看不到燈箱邊緣、下緣露出墊子外的底板、支架不壓墊子也不被手臂碰到、鏡頭不超過 35 cm，再讓牌面最大，見[front_cam 取景](#front_cam-取景)；2026-10-08 先放在 (0.344, 0, 0.31) m、看向 (0.222, 0, 0) m，同一天因手臂會碰到支架往後移 3 cm；再之前是 v0 的 side_cam，離軸 (0.22, 0.24, 0.30) m、看向 (0.22, 0.02, 0) m                                                                                                                                                                                                                                                                                                                                                                                     |
| 相機 clipping range                                                              | 0.01 至 1e6 m                                                                                                                        | 預設       | Isaac Lab `PinholeCameraCfg` 的預設；明確寫入，因為 USD 相機自己的預設近平面 1 m 會裁掉整個燈箱                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| 墊子位置                                                                         | 中心離 shoulder_pan 軸 0.23 m                                                                                                        | 決定       | v0 的 0.2324 m 往手臂取整；仍放得下 v0 的托盤                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 手臂位置                                                                         | 底板後緣齊燈箱開口，底面貼燈箱底板                                                                                                   | 實物       | 實機手臂夾在開口邊緣                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| 伺服馬達模型（kp、阻尼、armature、力矩上限、夾爪比例、庫倫摩擦、速度上限、延遲） | 見 `layout.json` 的 `arm_servo`                                                                                                      | 擬合       | Rhoban BAM PR #20 對 12 V STS3215 的 m1 擬合，換算見 `assets/robots/so_follower/README.md` 的 Servos                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| 驅動器阻尼                                                                       | PhysX b，Newton 0                                                                                                                    | 決定       | 伺服的阻尼 b 只算一次：Newton 從手臂 USD 讀到關節本身的阻尼 b（BAM `to_mujoco` 的寫法），PhysX 不讀，改由驅動器帶；見[重力下垂](#重力下垂)的「移動中的誤差」                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 關節 drive 類型                                                                  | force                                                                                                                                | 校正       | v0 在 PhysX 上量測：force 型和 Newton 差 0.0007 rad 以內，acceleration 型約鬆 20 倍                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| 手臂自碰撞                                                                       | 關閉                                                                                                                                 | 規格       | NVIDIA Sim-to-Real-SO-101-Workshop（`ce807d9`）與 Isaac Lab 內建 `SO101_CFG` 的設定                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| PhysX 求解迭代次數                                                               | 不設定                                                                                                                               | 預設       | Workshop 的 32 / 1 沒有理由，等實測需要再調                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 牌和夾爪的摩擦                                                                   | 不設定                                                                                                                               | 預設       | 原本的值沒有實測；PhysX 預設 0.5，Newton MuJoCo-Warp 預設 μ = 1.0                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| PP 板的顏色、粗糙度                                                              | sRGB (0.94, 0.94, 0.93)、0.4                                                                                                         | 估計       | 待量測                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| PP 板的折射率                                                                    | 1.49                                                                                                                                 | 文獻       | PP 常見的引用值                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| 泡棉墊的顏色、粗糙度                                                             | sRGB (0.08, 0.08, 0.08)、0.95                                                                                                        | 估計       | 待量測；只知道是黑色                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| 燈管外殼的顏色、粗糙度                                                           | sRGB (0.10, 0.10, 0.10)、0.6                                                                                                         | 估計       | 待量測；只知道是黑色                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| 燈管擴散罩的顏色、粗糙度、自發光                                                 | 白、0.8、白                                                                                                                          | 估計       | 待量測；自發光只讓它看起來是亮的，照明由 RectLight 負責                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| 固定側尖點                                                                       | gripper 座標系 (-9.95, -0.55, -104.75) mm                                                                                            | 實物       | 固定側列印零件 mesh 沿 -z 最低的頂點。夾爪末端近乎平面：42 個頂點在最低點上方 0.5 mm 內，分布約 3 × 3.5 mm；Newton 簡化過的凸包最低點高 0.06 mm、水平差約 1.3 mm                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 搆得到的半徑                                                                     | 0.3196 m                                                                                                                             | 校正       | `tools/check_reach.py --write`，2026-10-07：1 mm 格點上 62,370 點有 497 點（0.8 %，都在墊子遠端兩角）搆不到，取最近的一點減一個格距。圓形半徑排除了墊子 13.2 % 的面積，包括遠端約 1.5 cm 寬、其實搆得到的長條                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 搆得到的驗證：位置容差                                                           | 0.1 mm                                                                                                                               | 決定       | 任務最小的容差 1 mm（高度下限、推動門檻）的十分之一                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| 搆得到的驗證：格點                                                               | 1 mm                                                                                                                                 | 決定       | 任務容差的解析度                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 搆得到的驗證：隨機初始姿態                                                       | 每點 128 組，之後沿相鄰格點延續                                                                                                      | 數值       | 5 mm 格點上 16、32、64、128 組分別達 99.46、99.81、99.96、100 %，64 和 128 只差一點                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| 搆得到的驗證：關節極限權重、IK 迭代次數                                          | 不設定                                                                                                                               | 預設       | Newton IK 的預設；0.1 到 100 的權重結果差異不大，解是否在極限內另外硬性檢查                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 搆得到的驗證：夾爪開合                                                           | 閉合在下限 -10°                                                                                                                      | 實物       | 手臂 USD 的夾爪關節下限                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| 浮點容差                                                                         | 1e-6 m                                                                                                                               | 數值       | float32 在 0.1 m 量級的精度約 1e-7 m，往上取                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| N 的上限                                                                         | 17                                                                                                                                   | 規則       | 台灣麻將一副胡牌五組面子加一對、莊家起手 17 張（Four Winds Mahjong Rule Collection 等）；擺牌最多撐到 29                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| 停住的轉速門檻                                                                   | 不設                                                                                                                                 | 決定       | 擁有者指定，2026-10-08；之前是 0.046 rad/s（STS3215 每圈 4,096 個計數乘以 30 Hz），見[成功與失敗](#成功與失敗)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| 高度範圍                                                                         | -1 至 10 mm                                                                                                                          | 決定       | 擁有者指定；下限容許接觸時物理引擎的微小穿透                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 推動門檻                                                                         | 牌面四角位移 1 mm                                                                                                                    | 決定       | 擁有者指定                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| 停留時間                                                                         | 1 s（30 個控制步）                                                                                                                   | 決定       | 擁有者指定；用步數計數而不累加秒數，浮點誤差不會少算最後一步                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 時限                                                                             | 10 s                                                                                                                                 | 決定       | 擁有者指定，2026-10-08，原本 30 s：pi0.5 在 Reach7V0Faces 上找到目標的回合約 2 s 內就停定，scripted demo 約 3 s 內結束；30 s 的後段只讓已找到的回合有更多時間漂走                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| 起始姿勢                                                                         | 0°、-90°、90°、0°、0°、0°                                                                                                            | 決定       | 擁有者選的整數角度，`assets/__init__.py` 的 `SO101_REST_DEG`。`elbow_flex` 的 90° 是放寬後的範圍極限：這隻手臂的網格到 90.5° 前臂才碰到上臂（`assets/robots/so_follower/README.md` 的 Joint ranges）。2026-10-07 Docker 實測：PD 維持 1 s，每個關節都在 0.2° 內，最低點離燈箱底板 27 mm，手肘前後的零件不重疊                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 沒有指定 base seed 時                                                            | 0                                                                                                                                    | 決定       | 訓練的 seed 範圍從 0 開始；不傳 seed 的指令（例如 `zero_agent`）也可重現                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `images` 的格式                                                                  | 相機給的 uint8                                                                                                                       | 決定       | 和實機相機、LeRobot 錄的資料相同，正規化交給 policy                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| 目標牌面、牌的位置與 yaw                                                         | 均勻                                                                                                                                 | 決定       | 牌面在 42 種中均勻；位置在墊子上均勻，yaw 在 360° 內均勻，四角都在墊子上且在搆得到的半徑內                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| 擺牌的嘗試上限                                                                   | 每張 1,000 次，重來 1,000 次                                                                                                         | 數值       | N 從 1 到 29 各 1,000 個 seed：單張最多用 849 次，從來不必重來                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| 墊底隱形 collider 厚度                                                           | 5 cm                                                                                                                                 | 數值       | v0 在 MuJoCo-Warp 上觀察到牌會穿過 2 mm 的墊子；5 cm 只是夠厚                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 牌的 collider                                                                    | 方塊                                                                                                                                 | 數值       | v0 觀察到圓角 convex hull 在 Newton 的 MuJoCo solver 會陷進方塊；方塊和實物差在 1 mm 圓角內                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 牌的 MuJoCo 接觸參數                                                             | `solref` (0.01, 1.0)、`condim` 4                                                                                                     | 決定       | 2026-10-12：立著的牌在預設參數下搖晃不停、慢慢轉向；比較八種設定後採用這組，時間常數守住 MuJoCo 的「至少步長兩倍」，扭轉摩擦係數比實物的力臂小。只影響 Newton，見[牌的接觸參數](#牌的接觸參數)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| 停放格點                                                                         | 12 × 12、間距 4 cm                                                                                                                   | 決定       | 放得下整副 144 張，又在頂板範圍內                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| 每種牌面 spawn 幾張                                                              | 2                                                                                                                                    | 決定       | 第 11 階段在 CPU 上量過，算圖才是瓶頸；改張數也會改變干擾牌能不能重複，等雲端 GPU 的 benchmark 再決定                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| 物理頻率                                                                         | 210 Hz（decimation 7）                                                                                                               | 規格       | 上游手臂模型 newton-assets `a054754` `robotstudio_so101` 的 physics scene 設 200 Hz（`newton:timeStepsPerSecond`），取不低於它、又是 LeRobot 30 fps 整數倍的最小值。Isaac Lab 內建的 SO-101 task：stack 100 Hz，keyboard 100 Hz × 2 substeps                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| reset 後重算圖的次數（`num_rerenders_on_reset`）、建 env 時先跑一步物理          | 3、1 步                                                                                                                              | 決定       | Isaac Lab 預設 0，RTX 相機會沿用 reset 前算好的畫面：2026-10-08 錄的 Reach07 資料集，每回合第一幀是上一回合的結尾、還沒擺牌的空墊子，或全黑，第二幀起才正常，見 `experiments/mahjong/v1_pi05_reach07_zh_hant.md`。3 和 Isaac Lab 的 visuomotor task（GR1T2、Galbot stack）與 v0 相同，讓 RTX 的時間性抗鋸齒穩定。但物理還沒跑過任何一步時，RTX 不管 reset 寫了什麼、重算幾次，都畫出建好時的場景（手臂伸直、墊子上沒牌），所以 startup 事件 `step_physics_once` 先跑一步，之後的 reset 再重新擺好。2026-10-08 在 RTX A6000（PhysX、RTX）上，`tests/test_mahjong_reach_frames.py` 加這一步前第一次 reset 的畫面和下一步差 28.6，加了之後兩個測試都通過；Newton 的 renderer 兩種情況都不受影響。代價是有環境 reset 的那一步多算 3 次圖 |
| MuJoCo-Warp 摩擦錐、`impratio`、積分器                                           | elliptic、10、implicitfast                                                                                                           | 規格       | 同一個 physics scene 的 `mjc:option`；Isaac Lab 的 SO-101 stack task 也用這組                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| MuJoCo-Warp 其他求解設定（`ls_iterations` 等）、PhysX 設定                       | 不設定                                                                                                                               | 預設       | Isaac Lab 的預設；上游模型的 `ls_iterations` 20 不採用，v0 設 15 時印了 2.7 萬行 line search 警告                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `njmax`、`nconmax`                                                               | 1800、500                                                                                                                            | 數值       | 2026-10-07 Docker 實測：17 張牌在墊子上、59 張停在頂板，穩定 2 s 內每個 env 最多 1,122 列約束、約 402 個接觸，往上取到百位，當時是 1200、500；`test_mahjong_scene.py` 每次重驗，第 11 階段再驗手臂碰牌的情況。2026-10-12 牌加上扭轉摩擦（`condim` 4），每個接觸多一列約束，Reach17 的 scripted 回合最多 1,495 列，超過 1200 時接觸被丟掉、4 個回合全部判定推動；`njmax` 改成 1800，留約兩成餘裕。接觸數不變，`nconmax` 不動                                                                                                                                                                                                                                                                                                          |
| env 間距                                                                         | 1.0 m                                                                                                                                | 數值       | 各 env 的物理互不相干，只影響檢視；燈箱長邊 0.90 m 往上取整                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 相機 renderer                                                                    | Isaac Lab `MultiBackendRendererCfg`，依物理引擎選：Newton 用 Newton Warp，PhysX 用 Isaac Sim RTX（`tools/runtime.py` 的 `RENDERER`） | 決定       | 預設的 Newton Warp 在 kit-less 的 CPU 也出得了圖。2026-10-07 雲端實測：PhysX 下用 Newton Warp 時，`gripper_cam` 停在起始位置，不跟著夾爪走；換成 Kit 自己的 RTX 才跟著走                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Scripted policy：預備點高度                                                      | 5 到 10 cm，每回合均勻抽                                                                                                             | 文獻       | 下限 ManiSkill PickCube 的 5 cm，上限 Isaac Lab `lift_cube_sm.py` 的 10 cm；第 19 階段 `Sampler` 的 512 個回合離線規劃，從懸停點往上解到預備點全部可行                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Scripted policy：下降路徑的 IK 間距                                              | 1 mm                                                                                                                                 | 決定       | 任務容差的解析度，和 `check_reach.py` 的格點相同；每點以下面那點的解為起點，手臂不換構形                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Scripted policy：懸停高度                                                        | 3 到 8 mm，每回合均勻抽                                                                                                              | 校正       | 第 19 階段 Newton 上 64 個回合加上驗收的 8 種回合，補償後尖點高度偏差 −2.6 到 +1.64 mm，取整後讓尖點不碰牌面、不超過 10 mm；第 16 階段阻尼還算兩次時是 −1.82 到 +1.69 mm，下限 2 mm                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Scripted policy：關節峰值速度                                                    | 伺服上限 4.94 rad/s 的一半                                                                                                           | 決定       | 擁有者依第 16 階段的追隨誤差選定（阻尼還算兩次時，移動中偏離規劃路徑最多 12.3 mm）；第 19 階段修正後最多約 10 mm，休息姿勢到懸停 1.0 到 2.2 s                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Scripted policy：摩擦前饋                                                        | 0.2 N·m，只在 Newton 上                                                                                                              | 擬合       | 手臂 USD 的伺服模型（BAM 擬合）；PhysX 沒有這個摩擦，加了反而偏約 3 mm                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 起始偏移                                                                         | 錄製時建議 5°，預設 0                                                                                                                | 決定       | 實機加 `--sim-start` 之前，第 0 幀和起始姿勢差 2 到 4°（[第一次實機測試](../../../experiments/mahjong/v1_pi05_real_first_test_zh_hant.md#43-交換輸入)）；v0 的 `ARM_START_DEG` 也是 5°                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Scripted policy：懸停擾動的範圍與時間                                            | 見[懸停擾動](#懸停擾動)                                                                                                              | 決定       | 依實機換牌前的漂移（第一次實機測試的 5.3），多數較小；待用長時間懸停的評估校準                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `gripper_cam` 每次出圖前更新位姿                                                 | `update_latest_camera_pose=True`                                                                                                     | 規格       | Isaac Lab 的說明：關閉時用初始化當下的位姿。2026-10-07 實測關閉時，手臂受重力下垂約 1.3 cm 後鏡頭卡進 webcam 外殼，畫面全黑                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 燈管 mesh 分段、RectLight 離擴散罩 1 mm、底板判斷容差 1 mm                       | 32、1 mm、1 mm                                                                                                                       | 數值       | 只影響外觀或幾何判斷                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |

### 參數放哪裡

| 參數                                                                 | 位置                                                                               |
| -------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| 任務參數（牌數、高度範圍、位移門檻、停留時間、時限、每種牌面的張數） | `ReachSpec`，Python                                                                |
| 幾何（墊子範圍、手臂位置、相機、停放位置）                           | `layout.json`，由建置腳本從 USD 算出                                               |
| 尖點                                                                 | `layout.json`，由建置腳本從手臂的 USD 算出                                         |
| 搆得到的半徑                                                         | `reach.json`，由 `tools/check_reach.py --write` 量出                               |
| `front_cam` 的實機支架                                               | `layout.json`，由建置腳本從 C920 模型的螺孔與外框算出；`tools/check_stand.py` 讀它 |

v0 把任務參數寫在場景 USD 的 `customLayerData`，再經 `layout.json` 傳給 Isaac Lab；v1 不再這樣做。

### 套用的 Isaac Lab 慣例

依 Isaac Lab `c9f9e22` 的 `isaaclab_tasks/contrib/lift` 與外部專案範本 `tools/template/templates/external`：

| 慣例                         | 做法                                                                                                                                                                               |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mdp/`                       | 自己的 term 和 `isaaclab.envs.mdp` 合併在同一個命名空間，用 `lazy_export()` 加 `.pyi`                                                                                              |
| `config/<robot>/`            | 註冊和手臂專屬的 cfg 放在 `config/so101/`                                                                                                                                          |
| env cfg 分組                 | `SceneCfg`、`ActionsCfg`、`ObservationsCfg`、`EventCfg`、`TerminationsCfg` 各一個 `@configclass`                                                                                   |
| 手臂設定常數                 | `assets/so101.py` 的 `SO101_CFG`；Isaac Lab 內建的 `SO101_CFG` 用的 USD 沒有腕部相機、致動器參數也不同，只學寫法                                                                   |
| `physics=` preset            | 沿用 v0                                                                                                                                                                            |
| entry point `isaaclab.tasks` | 根專案改成可安裝，但只安裝 `env` 套件（`src/` 底下 `utils`、`data` 這類通用名稱不裝，免得撞名），`isaaclab list_envs`、`zero_agent`、`random_agent`、`benchmark` 都找得到這些 task |
| 註冊測試                     | 檢查每個 ID 的 entry point 與 cfg 路徑                                                                                                                                             |
| 資產路徑常數                 | `MAHJONG_ASSETS_DIR`；USD 依 repo 慣例放在根目錄的 `assets/`，不放進套件，也不用 Git LFS                                                                                           |

不套用的：`CommandsCfg`（目標和擺法要一起抽，拆成兩個 manager 會把一次抽樣拆成兩半）、`-Play` 版本、`agents/`、範本附的 docker 與 pre-commit。

### 從 v0 帶過來的檔案

| 類別       | 檔案                                                                                                                                                                                                                                            | 處理                                                                                                                    |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| v0 專屬    | `scripts/lightbox/build_lightbox.py` 裡燈箱、燈管、墊子、手臂擺放、side_cam 的部分；`src/env/lightbox/isaaclab/` 的手臂致動器參數、physics preset、相機設定；`newton/scene.py` 的 `ServoFeedforward`、`yaw_quat`；`notes/` 裡說明參數由來的紀錄 | 複製過來改寫；USD 由新的建置腳本重新產生，不手動複製。C920 模型和支架、房間光、托盤、牌架，以及 v0 自己寫的 IK 不帶過來 |
| 共用資產   | 手臂 `assets/robots/so_follower/`、牌組 `assets/objects/mahjong/`                                                                                                                                                                               | 留在原處引用；實機腳本、零點治具也用同一隻手臂，複製會產生兩份；牌面圖案是 CC BY-SA 4.0                                 |
| 第三方上游 | `assets/robots/so_follower/upstream/`                                                                                                                                                                                                           | 不進 git，照舊由 `fetch_so_arm.py` 下載                                                                                 |

`src/env/mahjong/` 原本的兩個檔案已移出：`viewer.py`（v0 所有 Newton viewer 的基底類別，也是牌組預覽工具）移到 `src/env/lightbox/newton/mahjong_viewer.py`，隨 v0 處理；`isaaclab_drop.py`（給 Isaac Lab 2.x 用、沒在 Isaac Sim 跑過的落地檢查）已刪除。

## Python 環境

Isaac Lab 和 LeRobot 目前分成兩個環境。之後要共用時，保留 LeRobot 0.6.1，用 uv 的 `override-dependencies` 放寬它的上限：

| 套件        | LeRobot 0.6.1 宣告 | 共用時的版本                       |
| ----------- | ------------------ | ---------------------------------- |
| torch       | `<2.12.0`          | 2.12.0                             |
| torchvision | `<0.27.0`          | 0.27.0                             |
| torchcodec  | `<0.12.0`          | 0.12.x                             |
| numpy       | `<2.3.0`           | 2.3.1，等於 Isaac Sim 6.1 釘的版本 |

2026-10-06 用 `uv pip compile`（Linux x86_64、Python 3.12）確認這組版本解得出來，但還沒實際安裝執行。LeRobot 的 numpy 上限來自 `opencv-python-headless` 4.12，4.13 已經沒有限制；torch 的上限有 [PR #4837](https://github.com/huggingface/lerobot/pull/4837) 在放寬。Mac 上用 MPS 訓練的環境無論如何要分開，因為 Isaac Sim 沒有 macOS 版。

## 實作順序

From scratch：新程式不 import `env.lightbox`，沿用的部分照[從 v0 帶過來的檔案](#從-v0-帶過來的檔案)複製後改寫，由 `test_mahjong_isolation.py` 把關。每個階段驗證通過後 commit 一次。

| 驗證環境                                   | 用途                               |
| ------------------------------------------ | ---------------------------------- |
| uv 環境                                    | 純邏輯的 pytest                    |
| PEP 723 腳本（`usd-core`）                 | 資產建置                           |
| 本機 Docker `isaaclab3-newton-cpu:c9f9e22` | Isaac Lab、Newton MuJoCo-Warp      |
| 雲端 PhysX                                 | 最後驗收時才用，會計費，先確認費用 |

| #    | 階段                                          | 檔案                                                                                                                                                                                                                                                   | 驗證                                                                                                                                                                                                                            |
| ---- | --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | `env` 可安裝並宣告 entry point                | `pyproject.toml`（`uv_build`，`module-name = "env"`）、`tasks/__init__.py`                                                                                                                                                                             | uv：`importlib.metadata` 找得到 entry point，原有測試全過；Docker：`uv pip install -e . --no-deps` 後 `isaaclab list_envs` 能執行                                                                                               |
| 2    | 牌面資料                                      | `faces.py`、`test_faces.py`、`test_isolation.py`                                                                                                                                                                                                       | uv pytest                                                                                                                                                                                                                       |
| 3    | 場景建置                                      | `scripts/mahjong/build_scene.py` 與各部件的模組，產出 `assets/scenes/mahjong/`                                                                                                                                                                         | 連續建兩次輸出相同；沒有解析不到的引用；42 種牌都有 collider                                                                                                                                                                    |
| 4    | 讀取幾何資料                                  | `layout.py` 與測試                                                                                                                                                                                                                                     | uv pytest                                                                                                                                                                                                                       |
| 5    | 手臂設定                                      | `assets/__init__.py`（`SO101_JOINTS`）、`assets/so101.py`                                                                                                                                                                                              | Docker：設定載入，致動器涵蓋六個關節                                                                                                                                                                                            |
| 6    | 尖點與搆得到的半徑                            | 尖點寫進 `layout.json`；`tools/check_reach.py` 用 `newton.ik` 量出半徑，寫進 `reach.json`                                                                                                                                                              | Docker：5 mm 格點在半徑內全部搆得到                                                                                                                                                                                             |
| 7    | 規格與擺牌                                    | `tasks/reach/spec.py`、`sampling.py`、`instruction.py` 與測試；定出 N 的上限                                                                                                                                                                           | uv pytest：不重疊、四角在墊子上、目標唯一、張數、同 seed 跨 N 對齊、可重現                                                                                                                                                      |
| 8    | 成功判定                                      | `tasks/reach/success.py` 與測試                                                                                                                                                                                                                        | uv pytest                                                                                                                                                                                                                       |
| 9    | Isaac Lab 場景                                | `scene_cfg.py`、`test_mahjong_scene.py`                                                                                                                                                                                                                | Docker：擺好 17 張、停放 59 張，2 s 內沒有一張牌的四角位移超過 1 mm；MuJoCo-Warp 用量在 `njmax`、`nconmax` 內；尖點與 Newton 的 FK（`newton.eval_fk`）差不到 0.1 mm；`gripper_cam` 跟著夾爪移動；兩台相機都出圖                 |
| 10   | Reach task                                    | `reach_env_cfg.py`、`mdp/`、`config/so101/`、`test_mahjong_registration.py`、`test_mahjong_reach_env.py`                                                                                                                                               | uv：註冊測試；Docker：17 個 cfg 都載入得了、`isaaclab list_envs`、`isaaclab zero_agent --task Mahjong-Reach5-SO101-v1`；reset 擺出和 `Sampler` 相同的牌、其餘停放；`extras` 與觀測正確；挪動一張牌只讓那個 env 以 `pushed` 結束 |
| 11   | 驗收                                          | `tools/smoke.py`；依結果調整最小間隙、每種牌面的張數與 `njmax`                                                                                                                                                                                         | Docker：每個 N 擺牌後 30 s 內沒有牌被判定推動，求解器用量在緩衝區內；`isaaclab benchmark runtime`，見[驗收結果](#驗收結果)                                                                                                      |
| 12   | 文件                                          | 這份 README 改成實際用法與狀態                                                                                                                                                                                                                         | pre-commit                                                                                                                                                                                                                      |
| 13   | 測試與工具可選物理引擎                        | `tools/runtime.py`、`tests/conftest.py`；`smoke.py` 與兩個 Isaac Lab 測試改用它                                                                                                                                                                        | Docker（Newton）：測試全過、`smoke.py` 照舊                                                                                                                                                                                     |
| 13.5 | 雲端 PhysX 檢查                               | 用 `skypilot/isaaclab/lab.yaml`；修正 PhysX 才出現的問題                                                                                                                                                                                               | Isaac Sim PhysX：env 的測試與 `smoke.py`；先確認費用                                                                                                                                                                            |
| 14   | 共用的 IK                                     | `tools/check_reach.py` 的 `Reach` 移到 `scripted/kinematics.py`                                                                                                                                                                                        | `check_reach` 測試照舊                                                                                                                                                                                                          |
| 15   | 前饋補償                                      | `scripted/feedforward.py`                                                                                                                                                                                                                              | Newton：補償前後的尖點誤差                                                                                                                                                                                                      |
| 16   | 量測                                          | 預備點高度上限、懸停殘差、速度比例，寫進[Scripted policy](#scripted-policy)                                                                                                                                                                            | Newton                                                                                                                                                                                                                          |
| 17   | 狀態機                                        | `scripted/reach_policy.py`                                                                                                                                                                                                                             | 單元測試、Newton                                                                                                                                                                                                                |
| 18   | 執行與驗收                                    | `tools/run_scripted.py`                                                                                                                                                                                                                                | Newton：每個 N 都成功                                                                                                                                                                                                           |
| 19   | 雲端 PhysX 驗收與修正                         | 驗收找到過衝後：`assets/so101.py` 的阻尼每個引擎只算一次；`feedforward.py` 改用 `mj_inverse`；`reach_policy.py` 從懸停點往上解出直線下降；`run_scripted.py` 印尖點殘差；`test_mahjong_scripted_plan.py`                                                | PhysX 第一次 119/136；修正後 Newton、PhysX 都 136/136                                                                                                                                                                           |
| 20   | 文件                                          | 這份 README 的 Scripted policy 改成實際狀態                                                                                                                                                                                                            | pre-commit                                                                                                                                                                                                                      |
| 21   | 共用的驅動迴圈                                | `scripted/rollout.py`；`run_scripted.py` 與 scripted 測試改用它                                                                                                                                                                                        | Newton：scripted 測試、`run_scripted.py` 照舊                                                                                                                                                                                   |
| 22   | 錄成 HDF5                                     | `recording.py`、`test_mahjong_recording.py`                                                                                                                                                                                                            | Newton：錄一個成功回合，欄位、形狀、`env_args` 都對                                                                                                                                                                             |
| 23   | 錄製工具                                      | `tools/record.py`、`test_mahjong_record.py`；轉換器的 30 Hz 測試                                                                                                                                                                                       | Newton 錄、uv 轉：幀數等於步數，每個回合有自己的指令                                                                                                                                                                            |
| 24   | 文件                                          | 這份 README 加上[錄製](#錄製)                                                                                                                                                                                                                          | pre-commit                                                                                                                                                                                                                      |
| 25   | 雲端錄製量測                                  | `record.py` 在 env 關閉前先關掉 recorder 的檔案（PhysX 下 Kit 留著 env，檔案一直鎖著，轉換打不開）                                                                                                                                                     | PhysX：轉換正常，見[錄製](#錄製)                                                                                                                                                                                                |
| 26   | 批次解下降路徑                                | `scripted/reach_policy.py`                                                                                                                                                                                                                             | Newton：136/136、規劃測試；PhysX：規劃少約 11 倍                                                                                                                                                                                |
| 27   | 文件                                          | 這份 README 的錄製量測與 IK                                                                                                                                                                                                                            | pre-commit                                                                                                                                                                                                                      |
| 28   | `front_cam` 取代 `side_cam`；停用手臂的標記球 | `scripts/mahjong/scene/front_camera.py`（原 `side_camera.py`）、`build_scene.py`、`scene/arm.py`、`check_scene.py`；`layout.py`、`scene_cfg.py`、`reach_env_cfg.py`、`tools/runtime.py` 與測試改名                                                     | 建兩次輸出相同、`check_scene.py`；uv pytest；Docker（Newton）：`test_mahjong_*.py` 165 個全過；渲染一個 Reach17 回合，`images` 是 `front_cam`、`gripper_cam`，兩台都看不到標記球                                                |
| 29   | `front_cam` 往後 3 cm，讓開手臂               | `scripts/mahjong/scene/front_camera.py`，重建 `env.usda`、`layout.json`                                                                                                                                                                                | 墊子遠端的目標 312 條規劃，腕部相機座離支架桿子 17.7 mm 以上；`check_scene.py`；uv pytest；Docker（Newton）：`test_mahjong_*.py` 全過                                                                                           |
| 30   | 支架檢查工具                                  | `tools/check_stand.py`、`test_mahjong_check_stand.py`；支架幾何由 `scene/front_camera.py` 寫進 `layout.json`、`layout.py` 讀出；`ReachPolicy.plan` 從 `reset` 拆出、`ArmKinematics.body_poses`                                                         | Docker（Newton）：`test_mahjong_*.py` 169 個全過；`check_stand` 4,992 條規劃最近 16.5 mm                                                                                                                                        |
| 31   | 托盤場景                                      | `scripts/mahjong/scene/tray.py`、`layout.json` 的 `tray`、`scene_cfg.tray_cfg`                                                                                                                                                                         | 建兩次輸出相同、`check_scene.py`；Docker（Newton）渲染 `front_cam` 確認看得到、沒被休息姿勢的夾爪擋住                                                                                                                           |
| 32   | 姿態 IK                                       | `scripted/kinematics.py` 的 `solve_pose`、`check_pose`、`top_down`；`test_mahjong_grasp_kinematics.py`                                                                                                                                                 | Docker（Newton）：新測試與 `check_reach`、Reach 規劃測試照舊                                                                                                                                                                    |
| 33   | 夾取搆得到的範圍                              | `scripted/grasp.py`、`tools/check_grasp.py`、`grasp.json`；姿態 IK 改用解析 Jacobian                                                                                                                                                                   | Docker（Newton）：0.24 m 內沒有夾不到的格點，半徑 0.2439 m；托盤兩個方向都搆得到                                                                                                                                                |
| 34   | 托盤的擺牌與判定                              | `tasks/tray/spec.py`、`sampling.py`、`success.py`、`instruction.py`；Reach `Sampler` 的 `Clearance`                                                                                                                                                    | uv pytest；Reach 的抽樣 1,500 個回合逐一相同                                                                                                                                                                                    |
| 35   | 托盤 task                                     | `tasks/tray/tray_env_cfg.py`、`mdp/`、`config/so101/`；Reach `lay_out` 可覆寫 spec、sampler、指令；`runtime.task_cfg`                                                                                                                                  | Docker（Newton）與 PhysX：註冊、reset、成功、掉落、推動                                                                                                                                                                         |
| 36   | 托盤的 scripted policy                        | `scripted/tray_policy.py`、`tray_bridge.py`、`tools/run_tray.py`、`test_mahjong_tray_plan.py`                                                                                                                                                          | Newton：`--pick-only` 8/8；PhysX：128/128，`pytest` 全過                                                                                                                                                                        |
| 37   | 斜夾的 IK                                     | `scripted/kinematics.py` 的 `tilted`、`solve_tilted`；`scripted/grasp.py` 的 `Clear`                                                                                                                                                                   |
| 38   | 最少傾斜的夾取範圍                            | `tools/check_grasp.py` 依距離分段的淨空區、`grasp.json`                                                                                                                                                                                                |
| 39   | 每張牌都有淨空區                              | `tasks/reach/sampling.py` 的 `Clearance`、`tasks/tray/sampling.py`                                                                                                                                                                                     |
| 40   | policy 依位置傾斜                             | `scripted/tray_policy.py`、`tools/run_tray.py` 的 `--target-radius`                                                                                                                                                                                    |
| 41   | 托盤的錄製                                    | `tools/record.py --task tray`、`recording.py`、`test_mahjong_tray_recording.py`                                                                                                                                                                        |
| 42   | 規劃加速、目標預設擺滿整塊墊子                | `scripted/tray_policy.py` 的 `distinct`、`tasks/tray/spec.py`、`sampling.target_radius`                                                                                                                                                                |
| 43   | 每個 chunk 一個 process、轉完即刪             | `tools/record.py`                                                                                                                                                                                                                                      |
| 44   | 轉換直接編碼影片（已撤回，見[錄製](#錄製)）   | `src/data/isaaclab_to_lerobot.py` 的 `streaming_encoding`                                                                                                                                                                                              |
| 45   | 同時錄多個 chunk                              | `tools/record.py --parallel`                                                                                                                                                                                                                           |
| 46   | 只擺紅中的托盤 task                           | `tasks/reach/spec.py` 的 `red`、`tasks/tray/config/so101`、`record.py`、`run_tray.py` 的 `--faces`                                                                                                                                                     |
| 47   | 丟掉開頭的 frame                              | `isaaclab_to_lerobot.py`、`record.py` 的 `--skip-frames`                                                                                                                                                                                               |
| 48   | ACT 從 Hub 讀資料、推 checkpoint              | `skypilot/train_act.yaml`                                                                                                                                                                                                                              |
| 49   | 評估托盤 task                                 | `tools/serve.py --task tray` 的 `TrayVectorEnv`、`test_mahjong_tray_serve.py`；結果見 [ACT 紅中實驗](../../../experiments/mahjong/v1_act_tray01_red_zh_hant.md)、[pi0.5 tray07_twos 實驗](../../../experiments/mahjong/v1_pi05_tray07_twos_zh_hant.md) |
| 50   | 轉換改回 PNG，檢查影片長度                    | `isaaclab_to_lerobot.py` 的 `check_videos`                                                                                                                                                                                                             |
| 51   | 分析托盤的評估                                | `tools/analyze_tray.py`（依進度與目標距離分類回合）、`tools/replay_tray.py`（在評估環境重播錄下的回合）、`src/grasp_probe.py`（policy 在訓練資料上的離線誤差）；`test_mahjong_tray_analyze.py`、`test_grasp_probe.py`                                  | uv pytest；`grasp_probe.py` 重算 ACT 200K 與先前相同                                                                                                                                                                            |
| 52   | 托盤的懸停擾動                                | `scripted/perturbation.py` 的 `PushRanges`、`tray_policy.py` 的 `perturb`、`tray_bridge.py`、`record.py`、`run_tray.py` 的 `--perturb`；`test_mahjong_tray_plan.py`、`test_mahjong_perturbation.py`                                                    | Docker（Newton）：測試全過，`run_tray.py --pick-only` 加不加 `--perturb` 都通過；PhysX：128/128                                                                                                                                 |
| 53   | 托盤的修正示範                                | `tray_policy.py` 的 `detour`、`PICK_DETOUR_P`、`PLACE_DETOUR_P`，`tray_bridge.py`、`record.py`、`run_tray.py` 的 `--detour`，`recording.py` 的 `pick_detour`；`test_mahjong_tray_plan.py`                                                              | Docker（Newton）：測試全過，`run_tray.py --pick-only` 加不加 `--detour` 都通過；PhysX 驗收待做                                                                                                                                  |

`top_cam` 的位置還沒定，第 3、9 階段先不放，`images` 組先只有 `front_cam`（第 28 階段前是 `side_cam`）和 `gripper_cam`。Scripted policy 已經完成，v0 的前饋補償與動作規劃都改寫過來了；另一個 commit 刪除 v0。

### 驗收結果

2026-10-07 在本機 Docker `isaaclab3-newton-cpu:c9f9e22`（aarch64，10 核）上，`physics=newton_mjwarp`、CPU。

**`tools/smoke.py --envs 4`**：N 從 1 到 17，每個 N 4 個 env 各跑一個 30 s 回合（seed 0），手臂停在休息姿勢、不碰牌，不開相機。68 個回合都以 `time_out` 結束。

| N   | 最大四角位移 | 約束列數峰值 | 接觸數峰值（每個 env） |
| --- | ------------ | ------------ | ---------------------- |
| 1   | 0.290 mm     | 931          | 324.5                  |
| 9   | 0.290 mm     | 1,027        | 362.2                  |
| 17  | 0.290 mm     | 1,123        | 401.5                  |

每多一張牌約多 12 列約束；N = 17 離 `njmax` 1200 還有 77 列，scripted policy 在 Newton 上的驗收（第 18 階段與第 19 階段重驗）裡約束列數和這裡相同，手臂移動、懸停在牌上時沒有多用。最大位移每個 N 都是 0.290 mm，來自每個 N 都有的同一張牌（同一個 seed 的目標牌位置不隨 N 改變）；第 9 階段跑 2 s 時是 0.054 mm，所以是 30 s 內的緩慢移動，不是落定。

**`isaaclab benchmark runtime --task Mahjong-Reach17-SO101-v1`**，隨機動作，含兩台相機，200 步：

| env 數 | 每步時間 | env 步數 / s |
| ------ | -------- | ------------ |
| 1      | 0.513 s  | 1.95         |
| 4      | 1.91 s   | 2.09         |

CPU 上多個 env 不會平行，吞吐量不隨 env 數增加；不開相機時每步 0.126 s，算圖約佔四分之三。一個 30 s 回合要約 7.7 分鐘，本機只適合測試，大量產生資料要用 GPU。

結論：最小間隙維持 0 mm，`njmax` 維持 1200，每種牌面的張數等雲端 GPU 量過再決定。2026-10-12 牌加上扭轉摩擦後，`njmax` 改成 1800，見[牌的接觸參數](#牌的接觸參數)。

**Scripted policy（第 18 階段）**：2026-10-07 在本機 Docker（Newton，CPU），`tools/run_scripted.py --envs 4 --episodes 2`，N 從 1 到 17，每個 N 8 個回合，共 136 個回合都以 `success` 結束。成功花 2.7 到 6.6 s；抽到的預備點 5.6 到 9.7 cm、懸停 2.7 到 7.6 mm。約束列數峰值從 931（N = 1）到 1,123（N = 17），和手臂不動的 `smoke.py` 相同：手臂一直沒碰到牌。同一個 seed 的目標和 policy 的亂數流不隨 N 改變，所以每個 N 的時間和高度相同。

**PhysX（第 13.5 階段）**：2026-10-07 在 RunPod 的 A40 上（`skypilot/isaaclab/lab.yaml`，Isaac Sim、`physics=isaacsim_physx`、`cuda:0`），相機用 RTX。`pytest tests/test_mahjong_*.py --physics isaacsim_physx --device cuda:0` 134 個通過、1 個跳過（只有 MuJoCo-Warp 才有的緩衝區檢查）；`smoke.py --envs 4` 的 68 個回合都以 `time_out` 結束，最大四角位移 0.000 mm，每個 N 34 到 66 s。開機約 52 分鐘，約 0.42 美元。

這次檢查找到並修正的問題，都只在 PhysX 或有 GPU 時出現：

| 問題                                                                                         | 修正                                                 |
| -------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| Kit 在 pytest 收集測試之後才啟動，這時 newton 已經載入 `pxr`，Kit 的 USD 擴充模組載入失敗    | `tests/conftest.py` 在 `pytest_configure` 就啟動 Kit |
| `check_reach.py` 的 warp 陣列沒指定 device，有 GPU 時落在 CUDA 上，和 CPU 上的模型不符       | 模型與陣列都用 `DEVICE = "cpu"`                      |
| `lay_out` 把 CPU 上的 env 編號傳給 PhysX 的 kernel                                           | 先移到 env 的 device                                 |
| PhysX 下用 Newton Warp renderer 時，`gripper_cam` 不跟著夾爪走                               | renderer 依物理引擎選，PhysX 用 RTX                  |
| reach env 的測試 fixture 出錯時沒關掉 env，後面的測試因為 `SimulationContext` 還在而全部出錯 | fixture 用 `try`、`finally` 關掉 env                 |

**PhysX（第 19 階段）**：2026-10-07 在 RunPod 的 A40 上，設定同第 13.5 階段。`pytest` 143 個通過、1 個跳過、1 個失敗：`test_mahjong_scripted.py` 的 Reach3 有一個環境推到牌。`run_scripted.py --envs 4 --episodes 2` 每個 N 都是 7 個成功、1 個推到牌，共 119/136。成功的回合停住後尖點偏差 0.0 mm（PhysX 沒有庫倫摩擦），但下降一結束尖點比規劃低 3 到 7 mm；原因與修正見[重力下垂](#重力下垂)的「移動中的誤差」。前兩台機器的 NVIDIA 驅動 570 比映像要的 580 舊，`lab.sh` 自動換機；開機到關機 65 分鐘，約 0.55 美元。

這次另外找到並修正的問題：

| 問題                                                                                                                                                           | 修正                                                                                                     |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `run_scripted.py` 在 Kit 啟動前就 import 了會載入 `pxr` 的 `scripted.bridge`，PhysX 下 Kit 起不來                                                              | 改在 `session()` 之後才 import                                                                           |
| 本機 64 個回合裡有一個在 Newton、PhysX 上都推到牌：預備點和懸停點的 IK 解是不同構形（`elbow_flex` +70° 對 −55°），關節空間內插讓尖點繞到牌旁 4 cm、牌面下 8 mm | 從懸停點沿垂直線往上解出下降路徑，每點以下面那點的解為起點；`test_mahjong_scripted_plan.py` 重驗這個回合 |

**Newton 重驗（第 19 階段修正後）**：2026-10-07 在本機 Docker（Newton，CPU）。`run_scripted.py --envs 4 --episodes 2` 17 個 N、136 個回合都以 `success` 結束，成功花 2.2 到 2.7 s；抽到的預備點 5.6 到 9.7 cm、懸停 3.6 到 7.6 mm；停住後尖點高度偏差 −2.6 到 −1.3 mm、水平 1.0 到 1.3 mm；約束列數峰值和 `smoke.py` 相同，手臂沒碰到牌。另外 8 個 env 各 8 個回合（N = 1）64 個都成功，高度偏差 −1.05 到 +1.64 mm、水平最多 2.90 mm；`Sampler` 的 512 個回合離線規劃全部可行。`pytest tests/test_mahjong_*.py` 156 個通過。

**PhysX 重驗（第 19 階段修正後）**：2026-10-07 在 RunPod 的 A40 上，設定同第 13.5 階段。`pytest` 155 個通過、1 個跳過；`run_scripted.py --envs 4 --episodes 2` 17 個 N、136 個回合都以 `success` 結束，成功花 2.2 到 2.7 s，停住後尖點偏差 0.0 mm（PhysX 沒有庫倫摩擦）；每個 N 141 到 159 s，本機 Newton 約 90 s。第一台機器就通過驅動檢查，開機到關機 70 分鐘，約 0.6 美元。

## 待討論

- Scripted policy：實機支架的避讓，見[Scripted policy](#scripted-policy)的「待實測」。
- 量測標成「估計」的材質：在燈管下用 C920 拍實物（泡棉墊、燈箱 PP 板、燈管），對照色卡取得顏色與粗糙度。
- `top_cam`：C910 的位置與校正。`front_cam` 拍不到整支手臂，要拍手臂可以交給它。
- 實機 `front_cam`：照 `layout.json` 的 `placement_in_box` 擺好後，用實機畫面和模擬對照；墊子靠鏡頭的兩個角離畫面邊只有約 5 px，擺歪就會切掉。
- Domain randomization。
- 錄製：依[錄製](#錄製)的量測決定正式錄製的 env 數與 chunk 大小；正式資料集不要和 `mahjong_v1_probe` 這類量測用的資料集合併，兩者從同樣的 seed 開始，回合會重複。
- 評估：資料集切分（依 `episode` 的 seed）、評估的目標牌分層、指標、上傳 Hub、實機評估。
- 共用 Python 環境的實際驗證。
- 牌組預覽工具 `mahjong_viewer.py` 會隨 v0 一起刪除，屆時要不要保留成獨立工具。
- 這份文件的英文版 `README.md`。
