# 麻將

讓 SO-101 在燈箱裡操作麻將牌：把牌放進托盤、立起來、排進牌架。同一組場景有兩套模擬，Newton 版直接用 Newton 跑 scripted policy，Isaac Lab 版把同樣的任務註冊成 gym task。模組與選項見 [src/env/lightbox](../../src/env/lightbox/README_zh_hant.md)。除非另外註明，指令都在 repository 根目錄執行。

## 場景與任務

### 模擬環境

| 環境      | 程式                         | 物理                                          | 執行在                                                         | 用途                                                          |
| --------- | ---------------------------- | --------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------- |
| Newton    | `src/env/lightbox/newton/`   | Newton 的 MuJoCo solver（CPU）                | 本機 Docker                                                    | scripted policy、Viser viewer、錄 LeRobot dataset             |
| Isaac Lab | `src/env/lightbox/isaaclab/` | PhysX，或 Newton MuJoCo-Warp（`physics=` 選） | 本機 Docker（Newton、CPU），或 SkyPilot 雲端 GPU（PhysX、RTX） | gym task、平行環境、在 Isaac Lab 跑 Newton 的 scripted policy |

兩邊共用 `assets/scenes/lightbox/` 的場景與 `lab/layout.json` 的配置，Isaac Lab 的 scripted runner 直接沿用 Newton 版的 policy。

### 麻將牌

場景用的牌來自 [`assets/objects/mahjong/`](../../assets/objects/mahjong/README_zh_hant.md)：一副台灣麻將，共 144 張、42 種牌面。資產 ID 是 `tiles/<ID>.usda` 的檔名，也是 `assets/scenes/lightbox/lab/layout.json` 裡的牌名。

| 花色   | English    | 牌面（中文 English）                            | 資產 ID                                                                 | 每種張數 | 用到的 task                                  |
| ------ | ---------- | ----------------------------------------------- | ----------------------------------------------------------------------- | -------- | -------------------------------------------- |
| 萬子   | Characters | 一萬到九萬，1 to 9 Characters                   | `characters_1` 到 `characters_9`                                        | 4        | 一萬、二萬、三萬：Pick、Sequence             |
| 筒子   | Dots       | 一筒到九筒，1 to 9 Dots                         | `dots_1` 到 `dots_9`                                                    | 4        | 二筒：Pick、Sequence                         |
| 索子   | Bamboo     | 一索到九索，1 to 9 Bamboo                       | `bamboo_1` 到 `bamboo_9`                                                | 4        | 二索：Pick、Sequence                         |
| 風牌   | Winds      | 東 East、南 South、西 West、北 North            | `wind_east`、`wind_south`、`wind_west`、`wind_north`                    | 4        | 無                                           |
| 三元牌 | Dragons    | 紅中 Red、青發 Green、白板 White                | `dragon_red`、`dragon_green`、`dragon_white`                            | 4        | 紅中：托盤、立牌、牌架的 task；青發：RackTwo |
| 花牌   | Flowers    | 梅 Plum、蘭 Orchid、菊 Chrysanthemum、竹 Bamboo | `flower_plum`、`flower_orchid`、`flower_chrysanthemum`、`flower_bamboo` | 1        | 無                                           |
| 季牌   | Seasons    | 春 Spring、夏 Summer、秋 Autumn、冬 Winter      | `season_spring`、`season_summer`、`season_autumn`、`season_winter`      | 1        | 無                                           |

各牌面的圖片，依花色排列：

| 花色   |                                                      1                                                       |                                                      2                                                       |                                                        3                                                         |                                                      4                                                       |                                                      5                                                       |                                                      6                                                       |                                                      7                                                       |                                                      8                                                       |                                                      9                                                       |
| ------ | :----------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------: | :--------------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------: |
| 萬子   | <img src="../../assets/objects/mahjong/textures/characters_1.png" alt="一萬" width="30" height="40"><br>一萬 | <img src="../../assets/objects/mahjong/textures/characters_2.png" alt="二萬" width="30" height="40"><br>二萬 |   <img src="../../assets/objects/mahjong/textures/characters_3.png" alt="三萬" width="30" height="40"><br>三萬   | <img src="../../assets/objects/mahjong/textures/characters_4.png" alt="四萬" width="30" height="40"><br>四萬 | <img src="../../assets/objects/mahjong/textures/characters_5.png" alt="五萬" width="30" height="40"><br>五萬 | <img src="../../assets/objects/mahjong/textures/characters_6.png" alt="六萬" width="30" height="40"><br>六萬 | <img src="../../assets/objects/mahjong/textures/characters_7.png" alt="七萬" width="30" height="40"><br>七萬 | <img src="../../assets/objects/mahjong/textures/characters_8.png" alt="八萬" width="30" height="40"><br>八萬 | <img src="../../assets/objects/mahjong/textures/characters_9.png" alt="九萬" width="30" height="40"><br>九萬 |
| 筒子   |    <img src="../../assets/objects/mahjong/textures/dots_1.png" alt="一筒" width="30" height="40"><br>一筒    |    <img src="../../assets/objects/mahjong/textures/dots_2.png" alt="二筒" width="30" height="40"><br>二筒    |      <img src="../../assets/objects/mahjong/textures/dots_3.png" alt="三筒" width="30" height="40"><br>三筒      |    <img src="../../assets/objects/mahjong/textures/dots_4.png" alt="四筒" width="30" height="40"><br>四筒    |    <img src="../../assets/objects/mahjong/textures/dots_5.png" alt="五筒" width="30" height="40"><br>五筒    |    <img src="../../assets/objects/mahjong/textures/dots_6.png" alt="六筒" width="30" height="40"><br>六筒    |    <img src="../../assets/objects/mahjong/textures/dots_7.png" alt="七筒" width="30" height="40"><br>七筒    |    <img src="../../assets/objects/mahjong/textures/dots_8.png" alt="八筒" width="30" height="40"><br>八筒    |    <img src="../../assets/objects/mahjong/textures/dots_9.png" alt="九筒" width="30" height="40"><br>九筒    |
| 索子   |   <img src="../../assets/objects/mahjong/textures/bamboo_1.png" alt="一索" width="30" height="40"><br>一索   |   <img src="../../assets/objects/mahjong/textures/bamboo_2.png" alt="二索" width="30" height="40"><br>二索   |     <img src="../../assets/objects/mahjong/textures/bamboo_3.png" alt="三索" width="30" height="40"><br>三索     |   <img src="../../assets/objects/mahjong/textures/bamboo_4.png" alt="四索" width="30" height="40"><br>四索   |   <img src="../../assets/objects/mahjong/textures/bamboo_5.png" alt="五索" width="30" height="40"><br>五索   |   <img src="../../assets/objects/mahjong/textures/bamboo_6.png" alt="六索" width="30" height="40"><br>六索   |   <img src="../../assets/objects/mahjong/textures/bamboo_7.png" alt="七索" width="30" height="40"><br>七索   |   <img src="../../assets/objects/mahjong/textures/bamboo_8.png" alt="八索" width="30" height="40"><br>八索   |   <img src="../../assets/objects/mahjong/textures/bamboo_9.png" alt="九索" width="30" height="40"><br>九索   |
| 風牌   |    <img src="../../assets/objects/mahjong/textures/wind_east.png" alt="東" width="30" height="40"><br>東     |    <img src="../../assets/objects/mahjong/textures/wind_south.png" alt="南" width="30" height="40"><br>南    |      <img src="../../assets/objects/mahjong/textures/wind_west.png" alt="西" width="30" height="40"><br>西       |    <img src="../../assets/objects/mahjong/textures/wind_north.png" alt="北" width="30" height="40"><br>北    |                                                                                                              |                                                                                                              |                                                                                                              |                                                                                                              |                                                                                                              |
| 三元牌 |  <img src="../../assets/objects/mahjong/textures/dragon_red.png" alt="紅中" width="30" height="40"><br>紅中  | <img src="../../assets/objects/mahjong/textures/dragon_green.png" alt="青發" width="30" height="40"><br>青發 |   <img src="../../assets/objects/mahjong/textures/dragon_white.png" alt="白板" width="30" height="40"><br>白板   |                                                                                                              |                                                                                                              |                                                                                                              |                                                                                                              |                                                                                                              |                                                                                                              |
| 花牌   |   <img src="../../assets/objects/mahjong/textures/flower_plum.png" alt="梅" width="30" height="40"><br>梅    |  <img src="../../assets/objects/mahjong/textures/flower_orchid.png" alt="蘭" width="30" height="40"><br>蘭   | <img src="../../assets/objects/mahjong/textures/flower_chrysanthemum.png" alt="菊" width="30" height="40"><br>菊 |  <img src="../../assets/objects/mahjong/textures/flower_bamboo.png" alt="竹" width="30" height="40"><br>竹   |                                                                                                              |                                                                                                              |                                                                                                              |                                                                                                              |                                                                                                              |
| 季牌   |  <img src="../../assets/objects/mahjong/textures/season_spring.png" alt="春" width="30" height="40"><br>春   |  <img src="../../assets/objects/mahjong/textures/season_summer.png" alt="夏" width="30" height="40"><br>夏   |    <img src="../../assets/objects/mahjong/textures/season_autumn.png" alt="秋" width="30" height="40"><br>秋     |  <img src="../../assets/objects/mahjong/textures/season_winter.png" alt="冬" width="30" height="40"><br>冬   |                                                                                                              |                                                                                                              |                                                                                                              |                                                                                                              |                                                                                                              |

- 中文的牌名取自 `assets/objects/mahjong/manifest.json`。英文的花色名稱各地說法不一：筒子也叫 Circles，索子也叫 Sticks，萬子也叫 Cracks；資產 ID 用的是表中的 `characters`、`dots`、`bamboo`。
- 花牌的編號依這副牌的牌面，是 1 梅、2 蘭、3 菊、4 竹。
- 圖片是資產的牌面貼圖 `textures/<ID>.png`，依實際牌面 22 × 29 mm 的比例顯示。牌面圖案改作自 Cangjie6 的 [Mahjong_eg_TW.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg)，以 CC BY-SA 4.0 授權，見 [ARTWORK_NOTICE.md](../../assets/objects/mahjong/ARTWORK_NOTICE.md)。
- Pick、Sequence 是擱置的 task（見下面的 Task），二筒、二索在其中是干擾牌。

### Task

由易到難排列。回合在成功判定通過或時間到時結束；目前還沒有 reward。

| Task        | Isaac Lab task ID              | 目標                         | 場景                            | 時限 | 成功判定          | Newton scripted policy        |
| ----------- | ------------------------------ | ---------------------------- | ------------------------------- | ---- | ----------------- | ----------------------------- |
| ReachSingle | `Mahjong-ReachSingle-SO101-v0` | 二筒單獨在墊子上，停在它上方 | `scene_reach_single.usda`       | 15 s | `tile_reached()`  | `reach --task single`         |
| ReachFixed  | `Mahjong-ReachFixed-SO101-v0`  | 七張牌中停在二筒上方         | `scene_reach.usda`              | 15 s | `tile_reached()`  | `reach --task fixed`          |
| ReachRandom | `Mahjong-ReachRandom-SO101-v0` | 七張牌中停在指令指定的牌上方 | `scene_reach.usda`              | 15 s | `tile_reached()`  | `reach --task random`         |
| TrayRound   | `Mahjong-TrayRound-SO101-v0`   | 紅中放進圓形托盤，yaw 不限   | `scene.usda`，托盤 `round_5mm`  | 20 s | `tile_seated()`   | `pick_place --tray round_5mm` |
| TrayRect    | `Mahjong-TrayRect-SO101-v0`    | 紅中轉到對齊後放進牌形托盤   | `scene.usda`，托盤 `rect_5x3mm` | 20 s | `tile_seated()`   | `pick_place`                  |
| Stand       | `Mahjong-Stand-SO101-v0`       | 紅中立起來，字面朝向手臂     | `scene_stand.usda`              | 30 s | `tile_standing()` | `stand_tile`                  |
| RackOne     | `Mahjong-RackOne-SO101-v0`     | 紅中立進牌架，靠著端擋       | `scene_rack_one.usda`           | 50 s | `tiles_in_rack()` | `rack --task rack_one`        |
| RackTwo     | `Mahjong-RackTwo-SO101-v0`     | 紅中、青發依序立進牌架       | `scene_rack.usda`               | 90 s | `tiles_in_rack()` | `rack`                        |

暫時擱置的 task 放在 `src/env/lightbox/isaaclab/shelved/`，要另外 import 才會註冊；它們需要辨識牌面：

| Task     | Isaac Lab task ID           | 目標                         | 場景                  | 時限  | Newton scripted policy |
| -------- | --------------------------- | ---------------------------- | --------------------- | ----- | ---------------------- |
| Pick     | `Mahjong-Pick-SO101-v0`     | 五張牌中只把二萬放進牌架     | `scene_pick.usda`     | 60 s  | `rack --task pick`     |
| Sequence | `Mahjong-Sequence-SO101-v0` | 一萬、二萬、三萬依序排進牌架 | `scene_sequence.usda` | 130 s | `rack --task sequence` |

Newton 另外有 `hand`：把紅中、青發並排立在墊子上（`scene_hand.usda`），沒有對應的 Isaac Lab task。

2026-10-02 以前，task ID 和資料集資料夾都帶著等級（例如 `l3a_tray_round`，現在是 `tray_round`）。在那之前的紀錄，例如 `act_20261001_192334` 的訓練設定、它的 wandb run，以及 `outputs/eval/` 裡的資料夾，用的是舊名稱：例如 `Mahjong-L3a-TrayRound`、`Mahjong-Reach-Single` 現在是 `Mahjong-TrayRound`、`Mahjong-ReachSingle`。舊的 L3a、L3b、L4、L5、L6 是 TrayRound、TrayRect、Stand、RackOne、RackTwo，L7、L8 是 Pick、Sequence。

三個 Reach task 用來在不夾取的情況下測 policy 分不分得出牌面：夾爪閉合，停在指定的牌正上方。墊子上的牌是一萬、二萬、三萬、二筒、二索、紅中、青發七張，正面朝上隨機擺放。三個 task 一步加一種能力：Single 只測定位，Fixed 再加上從干擾牌中認出二筒，Random 再加上把指令裡的牌名對應到牌面。同一個 seed 在三個 task 裡擺法相同，Single 只是拿掉另外六張牌，可以逐回合比較。Fixed 選二筒而不是二萬，因為在 pi0、pi0.5 的 224 × 224 輸入裡，墊子遠端的萬子筆畫會糊掉，花色則還分得開。

- 成功判定是 `tile_reached()`：夾爪兩片夾墊之間的點，離目標牌中心水平 12 mm 內、高 20 到 50 mm，手臂關節都停住，而且沒有任何一張牌被推動超過 5 mm。停在別張牌上方時，回合以失敗結束。
- Random 的指令是 "Move the gripper above the 2 of characters tile." 這類句子，每個回合依目標不同；錄成 HDF5 時，每個回合記下 `target`，轉成 LeRobot 資料集時換成對應的指令。

### 牌面辨識的肉眼檢查

Pick、Sequence 要分辨一萬、二萬、三萬，以及當干擾牌的二筒、二索。訓練 policy 之前，先把相機畫面縮成 policy 實際看到的大小，用肉眼確認牌面還分得出來；人眼都分不出來，換哪個模型都學不會，要先調相機。托盤、立牌、牌架的 task 只用紅中、青發，靠顏色就分得開，不需要這項檢查。Pick、Sequence 的畫面還沒檢查過。

LeRobot 各 policy 對 640 × 480 相機畫面的前處理：

| Policy     | 縮放後            | 前處理                                                  |
| ---------- | ----------------- | ------------------------------------------------------- |
| ACT        | 640 × 480，不縮放 | 無                                                      |
| pi0、pi0.5 | 224 × 168         | `resize_with_pad_torch`，保持比例縮放後補邊到 224 × 224 |
| SmolVLA    | 512 × 384         | `resize_with_pad`，保持比例縮放後補邊到 512 × 512       |

**指令**

1. 用 scripted policy 跑 Pick，錄兩台相機的影片，再拉回本機：

   ```sh
   skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.scripted \
     --task Mahjong-Pick-SO101-v0 --num_envs 4 --video_dir outputs/tile_check/pick
   skypilot/isaaclab/lab.sh pull outputs/tile_check/pick outputs/tile_check/pick
   ```

2. 取一幀縮成 policy 的大小，再用 nearest neighbor 放大 4 倍方便看。`side_cam` 取第 0 幀，五張牌都還在墊子上；`gripper_cam` 取夾爪接近牌、牌面還在畫面裡的那幀。SmolVLA 把 `224:168` 和 `896:672` 換成 `512:384` 和 `2048:1536`：

   ```sh
   ffmpeg -i outputs/tile_check/pick/env0_side_cam.mp4 \
     -vf "select=eq(n\,0),scale=224:168:flags=bilinear,scale=896:672:flags=neighbor" \
     -frames:v 1 outputs/tile_check/pick/env0_side_cam_224.png
   ```

3. 依結果決定下一步：

   | 結果                                    | 下一步                                                                                             |
   | --------------------------------------- | -------------------------------------------------------------------------------------------------- |
   | 兩台相機都看得出是哪張牌                | 直接訓練                                                                                           |
   | 勉強分得出，或只有 `gripper_cam` 分得出 | 比較各牌在 vision encoder 裡的 embedding 相似度，或做 linear probe；SmolVLA 預設凍結 VLM，特別需要 |
   | 都分不出                                | 先調相機位置、提高解析度或裁切畫面，再重新檢查                                                     |

- 以 TrayRect 資料集第 0 回合第 0 幀試過這個指令：紅中在墊子遠端的角落，`side_cam` 縮到 224 × 168 後牌面約 15 px 寬，只看得出一個紅色字形，筆畫已經糊掉。萬子之間只差上方一個字，在 `side_cam` 的 224 畫面裡大概分不出來，Pick、Sequence 可能要靠 `gripper_cam`。

## 流程

從 Isaac Lab 的 scripted policy 蒐集示範、訓練 policy、回到 Isaac Lab 評估，最後到實體手臂上測試。下面的大項依執行順序編號，每個子項各有一個段落，列出相關檔案與指令。

兩個 Python 環境（Isaac Lab 的 uv 專案和 repository 的 uv 專案）不互相 import，只透過檔案或 WebSocket 交換資料（見[依賴衝突](../../README_zh_hant.md#lerobot-與-isaac-lab-的依賴衝突)）。虛線箭頭是選用或還沒實作的步驟，虛線框是還沒實作的子項。

```mermaid
flowchart TB
  subgraph collect["1. 資料蒐集"]
    scripted["1.1 scripted policy<br/>scripted.py"]
    dart["1.2 DART 雜訊（選用）<br/>--action_noise_std"]
    record["1.3 錄製 HDF5<br/>record_dataset.py"]
    convert["1.4 轉換<br/>isaaclab_to_lerobot.py"]
    dataset[("1.5 LeRobot 資料集<br/>dataset/mahjong_isaac/")]
  end
  subgraph training["2. 訓練"]
    train["2.1 訓練 ACT<br/>train_act.yaml"]
    ckpt[("2.2 checkpoint<br/>pretrained_model")]
  end
  subgraph simeval["3. 模擬評估"]
    eval["3.1 lerobot-eval<br/>lab.sh eval"]
    serve["3.2 任務 server<br/>serve.py"]
    result[("3.3 評估結果<br/>outputs/eval/")]
  end
  subgraph real["4. 實機（SO-100）"]
    jointcal["4.1 關節校正<br/>so_follower_zero.py"]
    camcheck["4.2 相機對照<br/>compare_camera.py"]
    arpreview["4.3 AR 預覽（實驗中）<br/>replay_to_usdz.py"]
    realeval["4.4 實機評估<br/>（尚未實作）"]
  end

  dart -.->|加在手臂關節目標| scripted
  scripted --> record --> convert --> dataset --> train --> ckpt --> eval
  eval <-->|WebSocket| serve
  eval --> result
  jointcal -->|關節角度一致| camcheck
  dataset -->|參考幀| camcheck
  camcheck -.->|先對齊相機| realeval
  arpreview -.->|先看軌跡| realeval
  ckpt -.-> realeval

  classDef todo stroke-dasharray: 5 5
  class realeval todo
```

| 大項                       | 子項                                             | uv 專案                    | 執行在                  |
| -------------------------- | ------------------------------------------------ | -------------------------- | ----------------------- |
| [1. 資料蒐集](#1-資料蒐集) | [1.1 Scripted policy](#11-scripted-policy)       | Isaac Lab                  | `isaaclab` 叢集         |
|                            | [1.2 DART 雜訊（選用）](#12-dart-雜訊選用)       | Isaac Lab                  | `isaaclab` 叢集         |
|                            | [1.3 錄製 HDF5](#13-錄製-hdf5)                   | Isaac Lab                  | `isaaclab` 叢集         |
|                            | [1.4 轉換](#14-轉換)                             | repository                 | `isaaclab` 叢集         |
|                            | [1.5 LeRobot 資料集](#15-lerobot-資料集)         | repository                 | 本機                    |
| [2. 訓練](#2-訓練)         | [2.1 訓練 ACT](#21-訓練-act)                     | repository                 | `act-mahjong` 叢集      |
|                            | [2.2 Checkpoint](#22-checkpoint)                 | repository                 | 本機                    |
| [3. 模擬評估](#3-模擬評估) | [3.1 lerobot-eval](#31-lerobot-eval)             | repository                 | `isaaclab` 叢集         |
|                            | [3.2 任務 server](#32-任務-server)               | Isaac Lab                  | `isaaclab` 叢集         |
|                            | [3.3 評估結果](#33-評估結果)                     | 無                         | 本機                    |
| [4. 實機](#4-實機)         | [4.1 關節校正](#41-關節校正)                     | PEP 723 script、repository | 本機，接實體手臂        |
|                            | [4.2 相機對照](#42-相機對照)                     | PEP 723 script、repository | 本機，接實體相機與手臂  |
|                            | [4.3 AR 預覽（實驗中）](#43-ar-預覽實驗中)       | PEP 723 script、Docker     | 本機，加 iPhone 或 iPad |
|                            | [4.4 實機評估（尚未實作）](#44-實機評估尚未實作) | repository                 | 本機，接實體相機與手臂  |

## 1. 資料蒐集

在 `isaaclab` 叢集上用 Isaac Lab（PhysX、RTX）跑 scripted policy，把成功的回合錄成 LeRobot 資料集，再拉回本機。

### 1.1 Scripted policy

在 Isaac Lab 裡跑任務對應的 Newton scripted policy，所有環境同步推進，關掉任務的 termination，最後用任務的成功判定判定成敗。

**相關檔案**

- `src/env/lightbox/isaaclab/scripted.py`：runner。`--video_dir` 錄兩台相機的影片，`--viewport_video_dir` 錄 Kit viewport，`--hdf5_file` 用 Isaac Lab 的 recorder 錄 HDF5（見[錄製 HDF5](#13-錄製-hdf5)）。
- `src/env/lightbox/newton/pick_place.py`、`stand_tile.py`、`rack.py`：各 task 用的 policy，連同運動學和擺牌方式都直接沿用。
- `src/env/lightbox/isaaclab/terminations.py`：成功判定。
- `scripts/newton/benchmark_newton_tasks.sh`：在自寫模擬上每個 task 連跑 100 回合。

**指令**

```sh
# Cloud GPU, PhysX, watched on the VNC display
skypilot/isaaclab/lab.sh gui -m env.lightbox.isaaclab.scripted \
  --task <id> --num_envs 4 --viz kit

# Local CPU image, Newton MuJoCo-Warp
docker run --rm -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/src -w /workspace isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.isaaclab.scripted \
  --task <id> --num_envs 4 --device cpu --viz none physics=newton_mjwarp
```

#### 結果

同一套 scripted policy 跑在三種模擬上，都在 seed 0 下執行，手臂用 STS3215 伺服馬達模型。前兩種都透過 Newton 物理引擎，差別在底層的求解器：自寫模擬（`src/env/lightbox/newton/`）用 MuJoCo C，Isaac Lab 的 `newton_mjwarp` 用 MuJoCo-Warp，都在本機 CPU image 裡執行。第三種是 Isaac Lab 的 PhysX（`isaacsim_physx`），在 SkyPilot 租的 RunPod A40 上執行。表中是「成功回合數 / 總回合數」。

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

- 自寫模擬每個 task 連續跑 100 回合（`scripts/newton/benchmark_newton_tasks.sh`），每回合的牌位置都隨機。
- Isaac Lab 開 4 個平行環境、每個環境跑 1 回合，所以是 4 回合。MuJoCo-Warp 每個 task 的 4 回合都以同樣方式失敗：夾爪一碰到靜置在托盤或墊子上的牌，MuJoCo-Warp 就讓牌往下穿過去；多跑也不會改變結論。追查過程見[紀錄](../../src/env/lightbox/notes/2026-10-01-sts3215-and-mjwarp.md)。
- Reach task 不碰牌，所以 MuJoCo-Warp 讓牌往下穿的問題不會發生。夾爪停的位置離目標牌中心：自寫模擬最多 1.3 mm，MuJoCo-Warp 0.9 到 1.7 mm，PhysX 0.1 mm 以內。Reach task 的 PhysX 用 `lab.sh run`（headless）執行。
- PhysX 於 2026-10-02 用上面的 `lab.sh gui` 指令執行。Stand 的 4 回合牌面朝向都偏了 -6.3° 到 -6.9°，在 `tile_standing()` 容許的 20° 以內。原因是牌放開後以底邊為支點倒回直立時，PhysX 讓它繞垂直軸轉了約 6°，見[紀錄](../../src/env/lightbox/notes/2026-10-01-isaaclab-bringup.md) 3.12；RackOne、RackTwo 的牌面朝向誤差都在 3° 以內。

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

- 自寫模擬用 `scripts/media/record_newton_view.sh <dir> 5 <秒數> <policy>` 錄製，5 是 viewer 的「Isaac Lab」視角，與 Kit viewport 的 `KIT_EYE`、`KIT_LOOKAT` 和 60° 水平視角相同。viewer 在本機 CPU 上只跑到實際時間的一半左右，所以轉檔時依面板上的模擬時間換算加速倍率。
- Isaac Lab 用 `scripted --num_envs 1 --viz kit --viewport_video_dir <dir>` 錄製（Isaac Lab 的 `VideoRecorder`），影片本身就是模擬時間。
- 兩邊都用 `scripts/media/to_webp.py` 轉檔。
- Reach task 以模擬時間的 1 倍播放。ReachRandom 的兩段都選了目標是二萬的回合（seed 1 的第 9 回合和第 1 回合），擺法不同。自寫模擬那一欄的錄影，從 viewer 重置手臂的那一幀開始剪，到下一次重置之前結束。

### 1.2 DART 雜訊（選用）

錄製時在手臂關節的目標上加時間相關的雜訊，讓手臂偏離 scripted policy 的軌跡，夾爪不加；資料集裡的 action 仍是 policy 原本的目標，等於示範了怎麼回到原本的軌跡（Laskey et al., "DART: Noise Injection for Robust Imitation Learning", CoRL 2017）。目前還沒用它錄過資料集，`--action_noise_std` 該設多少也還沒試。

**相關檔案**

- `src/env/lightbox/action_noise.py`：Ornstein-Uhlenbeck 雜訊。每一步各自抽樣的雜訊幾乎會被位置控制的關節濾掉，所以用會持續漂移一段時間的雜訊。
- `src/env/lightbox/isaaclab/scripted.py`：`--action_noise_std`（每個手臂關節幾弧度，預設 0 表示不加）、`--action_noise_tau`（相關時間，預設 0.5 秒）。雜訊有自己的亂數流，同一個 seed 加不加雜訊，牌的位置都一樣。
- `src/data/isaaclab_to_lerobot.py`：HDF5 有 `intended_actions` 時拿它當 action，不用實際送出的目標。

**指令**

`record_dataset.py` 不認得的參數會轉交給 `scripted.py`，所以直接加在錄製指令後面：

```sh
skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
  --task <id> --num_envs <環境數> --episodes 60 --root dataset/mahjong_isaac/<名稱> \
  --no-hdf5_compression --action_noise_std <弧度> --action_noise_tau 0.5
```

### 1.3 錄製 HDF5

`record_dataset.py` 一批一批跑 `scripted.py --hdf5_file`，每批換一個 seed。每批用 Isaac Lab 的 recorder（`ActionStateRecorderManagerCfg`）錄成 HDF5，成功與失敗的回合分成兩個檔案，再交給[轉換](#14-轉換)；轉換與下一批錄製同時進行，轉完就刪掉 HDF5。成功回合數達到 `--episodes` 或跑滿 `--max_batches` 批時停止。

**相關檔案**

- `src/env/lightbox/isaaclab/record_dataset.py`：分批錄製並呼叫轉換。`--example_hdf5` 另外保留 1 個成功回合的 HDF5（Isaac Lab 格式，gzip）當範例。
- `src/env/lightbox/isaaclab/scripted.py`：`--hdf5_file` 錄 HDF5；`--no-hdf5_compression` 不壓縮。

**指令**

於 2026-10-02 在 SkyPilot 租的 RunPod A40（48 GB VRAM、7.65 核 CPU）上，各 task 錄 60 個成功回合：

```sh
skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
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

**指令**

資料集錄在 pod 上，`dataset/` 被 git 忽略，要自己拉回本機：

```sh
skypilot/isaaclab/lab.sh pull dataset/mahjong_isaac/<名稱> dataset/mahjong_isaac/<名稱>
```

用 Rerun viewer 預覽一個回合的兩台相機畫面，以及關節狀態與 action 隨時間的變化。在 macOS 上 torchcodec 找不到它支援的 FFmpeg，會先印出一段 traceback，LeRobot 再改用 PyAV，畫面照樣讀得到。

```sh
uv run lerobot-dataset-viz --repo-id local/tray_round \
  --root dataset/mahjong_isaac/tray_round --episode-index 0
```

## 2. 訓練

把資料集上傳到另一個 SkyPilot 叢集訓練 policy，再把 checkpoint 下載回本機。

### 2.1 訓練 ACT

用 TrayRound 資料集訓練 ACT，於 2026-10-02 透過 SkyPilot 在 RunPod RTX PRO 4500 Blackwell（32 GB VRAM）上執行。沿用 `scripts/train_lerobot.sh` 的 ACT preset（ResNet-18 backbone、100 步 chunk、batch 8），但只跑 50,000 步。

**相關檔案**

- `skypilot/train_act.yaml`：SkyPilot task。`DATASET` 是 `dataset/` 下的目錄，`TRAIN_ARGS` 傳額外的 `lerobot-train` 參數；資料集被 git 忽略，所以用 `file_mounts` 上傳。
- `scripts/train_lerobot.sh`：ACT 與 PI0 的 preset。

**指令**

```sh
sky launch -c act-mahjong --secret WANDB_API_KEY \
  --env DATASET=mahjong_isaac/tray_round --env TRAIN_ARGS="--steps=50000" \
  -i 30 --down skypilot/train_act.yaml
```

| Task      | Policy | Batch | 步數   | Epoch | 速度                          | 訓練時間 | 叢集時間 | 費用     | 最終 loss              |
| --------- | ------ | ----- | ------ | ----- | ----------------------------- | -------- | -------- | -------- | ---------------------- |
| TrayRound | ACT    | 8     | 50,000 | 32.6  | 11.4 step/s（每秒 91 個樣本） | 73.0 分  | 81.5 分  | 約 $0.98 | 0.044（L1 loss 0.042） |

- 訓練時間從第一步算到最後一個 checkpoint。叢集時間另外加上訓練前約 5.5 分鐘（開機、同步 workdir 與資料集、`uv sync`）和訓練後約 3 分鐘（上傳 wandb、下載、關機）。費用以叢集時間乘上 RunPod 每小時 $0.72 計算。
- 瓶頸在 GPU：每步更新 0.085 秒、讀資料 0.001 秒（8 個 worker，用 torchcodec 解 AV1 影片），GPU 使用率 90%，32 GB 只用了 3.7 GB。加大 `--batch_size` 應該能提高每秒樣本數，但 ACT 的 learning rate 是配 batch 8 設定的，還沒試過。
- loss 是訓練 loss；成功率見[評估結果](#33-評估結果)。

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

## 3. 模擬評估

把 checkpoint 送回 `isaaclab` 叢集，在錄資料用的同一個模擬（PhysX、RTX）裡評估成功率。

### 3.1 lerobot-eval

用 `skypilot/isaaclab/lab.sh eval` 在雲端 GPU 上以 PhysX 加 RTX 評估 checkpoint。`lerobot-eval` 在 repository 的 uv 專案執行，透過 WebSocket 驅動 Isaac Lab 裡的[任務 server](#32-任務-server)。結果見[評估結果](#33-評估結果)。

**相關檔案**

- `skypilot/isaaclab/lab.sh`：`eval` 子指令。
- `src/env/lightbox/lerobot_plugin/`：註冊 `--env.type=mahjong`，在 server 的弧度和資料集的單位之間換算。
- `src/env/remote/client.py`：gymnasium `VectorEnv`，把 `reset`、`step` 等呼叫轉給 server。
- `src/models/dummy/`：不看 observation 的 policy（`--policy.type=dummy`），沒有 checkpoint 時用來測試環境與評估流程。

**指令**

先開好 `isaaclab` 叢集（見[雲端：SkyPilot](../../README_zh_hant.md#雲端skypilot)），再把下載回來的 checkpoint 交給 `eval`。路徑要相對於 repository 根目錄，指到含有 `config.json` 的 `pretrained_model`：

```sh
skypilot/isaaclab/lab.sh eval \
  outputs/lerobot/<job name>/checkpoints/050000/pretrained_model \
  Mahjong-TrayRound-SO101-v0 --num_envs 4 --n_episodes 50
```

`eval` 依序做三件事：

1. `lab.sh push` 把 checkpoint 同步到 pod 上的同一個路徑；checkpoint 被 git 忽略，`sky exec` 不會同步它。
2. 在 pod 上執行 `env.lightbox.isaaclab.serve --lerobot_eval`：先在 repository 的 uv 專案啟動 `lerobot-eval`，再在 Isaac Lab 的 uv 專案啟動任務 server，兩邊透過 `ws://127.0.0.1:8765` 連線。`--eval.batch_size` 會自動設成 `--num_envs`；`lerobot-eval` 結束後 server 也跟著結束，並沿用它的 exit status。
3. `lab.sh pull` 把結果拉回本機，見[評估結果](#33-評估結果)。

- 預設在 VNC 顯示器上開 Kit viewport，畫面跟著 `env_0`，用 `skypilot/isaaclab/lab.sh vnc` 觀看，同時以模擬時間 30 fps 錄成 `viewport/` 下的片段。即使只有一個環境，模擬也只有真實時間的約七分之一，VNC 畫面不會流暢，要看流暢的畫面就看錄下來的片段。加 `--viz none` 改成 headless，約快 10 %。
- ACT 要加 temporal ensembling：`--eval_arg=--policy.n_action_steps=1 --eval_arg=--policy.temporal_ensemble_coeff=0.01`。ACT 預設一次規劃 100 步（3.3 秒），中間不看畫面，抓不準牌。
- 環境數 25 最快：渲染每幀約有 160 ms 的固定成本，環境多才攤得掉；但傳輸和 client 的時間隨環境數線性增加，50 個反而比 25 個慢。各階段的時間見 [src/env/lightbox](../../src/env/lightbox/README_zh_hant.md#雲端-gpu)。
- `serve.py` 的參數：`--num_envs`（預設 2）、`--n_episodes`（預設 50）。其他 `lerobot-eval` 參數用 `--eval_arg` 一個一個傳，例如 `--eval_arg=--seed=0`。

在本機要分兩個終端機自己啟動。先照[任務 server](#32-任務-server) 開 server，等它印出 "listening" 之後再執行 `lerobot-eval`；`--eval.batch_size` 要等於 server 的 `--num_envs`：

```sh
PYTHONPATH=src uv run lerobot-eval --policy.path=<pretrained_model> \
  --env.discover_packages_path=env.lightbox.lerobot_plugin --env.type=mahjong \
  --env.task=Mahjong-TrayRect-SO101-v0 \
  --eval.batch_size=2 --eval.n_episodes=10 --output_dir=outputs/eval/tray_rect

# Without a checkpoint: random actions in [-5, 5], in the dataset's units
PYTHONPATH=src uv run lerobot-eval \
  --policy.discover_packages_path=models.dummy --policy.type=dummy \
  --policy.mode=random --policy.low=[-5] --policy.high=[5] \
  --env.discover_packages_path=env.lightbox.lerobot_plugin --env.type=mahjong \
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

- `src/env/lightbox/isaaclab/serve.py`：任務 server；`--lerobot_eval` 讓它自己啟動 `lerobot-eval`；`reset(options={"layout_seed": s})` 照錄製時的方式擺牌。
- `src/env/lightbox/replay.py`：透過 server 回放資料集的 action，檢查評估環境是否跟錄製一致。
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
> 本機只能驗證流程，不能評估 policy。Newton 的 renderer 畫不出泡棉墊、`gripper_cam` 一片黑，和資料集裡的 RTX 畫面不同；MuJoCo-Warp 上牌也會往下陷（見[紀錄](../../src/env/lightbox/notes/2026-10-01-sts3215-and-mjwarp.md)）。

### 3.3 評估結果

每次評估存在 `outputs/eval/<task>_<UTC 時間>/`。2026-10-02 用 [2.1](#21-訓練-act) 的 checkpoint 跑 TrayRound，`lerobot-eval` 的 seed 從 1000 開始：

| Action chunk                        | GPU  | 回合 | 成功      | 時間    |
| ----------------------------------- | ---- | ---- | --------- | ------- |
| ACT 預設：一次規劃 100 步（3.3 秒） | A40  | 10   | 0         | 10 分鐘 |
| Temporal ensembling，每步重新規劃   | L40S | 50   | 5（10 %） | 21 分鐘 |

- 時間是 rollout 的時間，不含開機。完整的那輪是 `--num_envs 25`、開 Kit 並錄 viewport。
- policy 會移到牌旁邊，但抓得不準：夾爪壓在牌上，或把牌推開，然後停在那裡。在兩個訓練回合上做 open loop，它的 action 每個關節平均差 1.5 到 2 度（wrist roll 約 4 度），最多差 10 到 28 度。
- 成功的是第 3、13、37、42、45 回合，都不在 `env_0`，所以 viewport 片段裡只有失敗的回合。從影片檢查的一次成功，判定通過時牌已在托盤裡，但還夾在夾爪中。
- 評估環境本身跟錄製一致：透過同一個 server、從錄製時的擺放回放資料集自己的 action，訓練用的 50 個回合全部成功，所以失敗來自 policy。
- 每步的時間拆解、A40 與 L40S 的比較、回放檢查的指令，以及還沒測的部分，見 [src/env/lightbox](../../src/env/lightbox/README_zh_hant.md#雲端-gpu)。

**相關檔案**

- `outputs/eval/<task>_<UTC 時間>/eval_info.json`：`lerobot-eval` 的統計，`overall.pc_success` 是成功率。
- `outputs/eval/<task>_<UTC 時間>/videos/`：`lerobot-eval` 錄的前 10 個回合，`side_cam` 畫面。
- `outputs/eval/<task>_<UTC 時間>/viewport/`：開 Kit 時錄的 viewport，每段 20 秒、30 fps、1280 × 720，跟著 `env_0`。

**指令**

`lab.sh eval` 結束時會自動拉回結果並印出成功率。按 Ctrl+C 只會停止顯示 log，job 仍在 pod 上執行，這時拉回的結果可能不完整；job 結束後再拉一次，並讀出成功率：

```sh
skypilot/isaaclab/lab.sh pull outputs/eval/<dir> outputs/eval/<dir>
uv run python -c "import json, sys; o = json.load(open(sys.argv[1]))['overall']; \
print(f\"success {o['pc_success']:.1f}% of {o['n_episodes']} episodes\")" \
  outputs/eval/<dir>/eval_info.json
```

## 4. 實機

模擬和資料集用的是 SO-101，實體手臂是 SO-100（12 V、保留減速齒輪），兩者的落差還沒量過。實體設備見[機器人與設備](../../README_zh_hant.md#機器人與設備)。

### 4.1 關節校正

讓實體手臂經 LeRobot 讀出的關節角度，和模擬手臂、資料集的角度一致，`hold_pose.py` 和之後的實機評估才能直接用資料集的數值。還沒在實體手臂上做過。

LeRobot 0.6.1 開啟 `use_degrees` 時，0 度是校正時記錄到的範圍中點；`lerobot-calibrate` 的「移到中間」那一步只設定 homing offset，讓當下的姿勢讀成 2047。模擬手臂的零點在每個手臂關節 limit 的中間。所以在那一步把實體手臂擺成模擬的零點姿勢，再把記錄到的範圍改成以 2047 為中心，兩邊的 0 度就是同一個姿勢。

- **要重新校正。** 目前的 `my_so100_follower.json` 裡，`shoulder_lift` 和 `elbow_flex` 的範圍是 0 到 4094、0 到 4095，多半是校正時擺的姿勢離中點太遠，掃範圍時編碼器繞過了 0 和 4095，讀值在那裡會跳 360°。`so_follower_zero.py recenter` 會拒絕這種檔案。
- **方向只能檢查，不能修正。** degree 模式會忽略 calibration 的 `drive_mode`，關節轉向如果和模擬相反，要另外在程式裡換算。夾爪是 0 到 100 模式，`drive_mode` 有作用，`recenter` 會自己設定。
- **夾爪以閉合為準。** 模擬夾爪的下限 -10° 時，兩片夾爪尖端相距約 2 mm，所以在「移到中間」那一步讓實體夾爪閉合，`recenter` 再從那裡往張開的方向取模擬的 110°。資料集的 0 到 100 和實機就是同樣的開口角度。
- **範圍取兩者中較窄的。** 實機限位比模擬窄的關節，寫入的範圍以實機為準，`recenter` 會印出來。範圍同時是馬達的位置上限。

**相關檔案**

- `scripts/real/so_follower_zero.py`：`pose` 從模擬手臂的 USD 印出零點姿勢與各關節的正方向；`recenter` 把 `lerobot-calibrate` 寫出的校正檔改成以零點為中心，另存一份，不改原本的檔案。依 PEP 723 標頭用 `uv run` 執行。
- `~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json`：LeRobot 的校正檔。

**指令**

1. 印出要擺的零點姿勢，以及每個關節正方向的轉法：

   ```sh
   uv run scripts/real/so_follower_zero.py pose
   ```

   零點姿勢是上臂往前傾約 14°、前臂和手腕朝正前方水平，夾爪轉軸接近水平、活動夾爪在上。用伺服馬達 horn 的中心當關節軸的位置，拿尺量兩個軸心的前後與高度差：

   | 關節            | 零點姿勢                                                            |
   | --------------- | ------------------------------------------------------------------- |
   | `shoulder_pan`  | 手臂朝正前方，和底座的左右對稱線平行；手臂本身在對稱線右側 18.3 mm  |
   | `shoulder_lift` | `elbow_flex` 軸心在 `shoulder_lift` 軸心前方 28.0 mm、上方 112.6 mm |
   | `elbow_flex`    | `wrist_flex` 軸心在 `elbow_flex` 軸心前方 134.9 mm、上方 5.2 mm     |
   | `wrist_flex`    | `wrist_roll` 的轉軸水平，和 `wrist_flex` 軸心同高                   |
   | `wrist_roll`    | 夾爪轉軸左右向，左端高 2.8°；活動夾爪在固定夾爪上方                 |
   | `gripper`       | 閉合                                                                |

2. 校正 follower，另取一個 `id`，不覆蓋目前的檔案。「移到中間」那一步扭力是關閉的，要扶住手臂維持上面的零點姿勢再按 Enter；接著把每個關節推到兩端的機構限位：

   ```sh
   uv run lerobot-calibrate --robot.type=so100_follower --robot.port=<port> \
     --robot.id=so100_raw
   ```

3. 改成以零點為中心，另存成新的 `id`：

   ```sh
   uv run scripts/real/so_follower_zero.py recenter \
     ~/.cache/huggingface/lerobot/calibration/robots/so_follower/so100_raw.json \
     --out ~/.cache/huggingface/lerobot/calibration/robots/so_follower/so100_sim.json
   ```

4. 之後連手臂都用 `--robot.id=so100_sim`（`hold_pose.py` 是 `--id so100_sim`）。第一次連線時 LeRobot 會問要不要用這個檔案，按 Enter 寫進馬達。
5. 檢查方向：用 `lerobot-teleoperate` 或在扭力關閉時手動轉動，每個關節往正方向轉一點，和 `pose` 印出的方向比對。全部一致，校正就完成了；有相反的關節，要另外在程式裡換算。
6. 用 [4.2 相機對照](#42-相機對照)驗證：讓手臂停在資料集的幾幀，看實機手臂和模擬手臂疊不疊得上。

leader 也要照同樣步驟校正（`lerobot-calibrate --teleop.type=so100_leader`，校正檔在 `teleoperators/so_leader/`），遙控錄下的實機資料才會和模擬的角度一致。

### 4.2 相機對照

把實體的 `side_cam`、`gripper_cam` 和模擬為它們渲染的畫面拿來對照，確認相機的位置和鏡頭跟資料集一致。只做比對，不會修改相機或場景。完整步驟、按鍵和驗證方式見 [src/env/lightbox 的「對照實機相機」](../../src/env/lightbox/README_zh_hant.md#對照實機相機)。

**相關檔案**

- `scripts/real/calibrate_camera.py`：產生 A4 棋盤格，在 640 × 480 下校正 webcam 的內參。依 PEP 723 標頭用 `uv run` 執行。
- `scripts/real/compare_camera.py`：把 webcam 即時畫面透過場景的鏡頭重新映射，疊在資料集同一台相機的畫面上。依 PEP 723 標頭用 `uv run` 執行。
- `src/env/lightbox/real/hold_pose.py`：讓實體 follower 停在資料集某一幀的關節狀態，補上伺服馬達的下垂，最後放回原位。在 repository 的 uv 專案執行，需要 LeRobot。還沒在實體手臂上跑過。

**指令**

1. 內參，每台相機做一次。先設定好對焦，以 100 % 比例列印棋盤格並量一格的邊長：

   ```sh
   uv run scripts/real/calibrate_camera.py pattern outputs/chessboard.svg
   uv run scripts/real/calibrate_camera.py capture --camera 0 \
     --out outputs/camera_calib/side_cam --square-mm 24.0
   ```

2. `side_cam`：把場景擺成和參考幀相同，移動實體 C920 直到墊子、牌架和牆面對齊。牌的位置每回合都隨機，以固定不動的物件對齊：

   ```sh
   uv run scripts/real/compare_camera.py --camera 0 --key side_cam \
     --intrinsics outputs/camera_calib/side_cam/intrinsics.json \
     --dataset dataset/mahjong_isaac/tray_round --episode 0 --frame 0
   ```

3. `gripper_cam`：選一幀夾爪往下看墊子的畫面，在一個終端機讓手臂停在該幀，在另一個終端機比對：

   ```sh
   PYTHONPATH=src uv run python -m env.lightbox.real.hold_pose \
     --port <port> --id <robot id> \
     --dataset dataset/mahjong_isaac/tray_round --episode 0 --frame <frame>
   uv run scripts/real/compare_camera.py --camera 1 --key gripper_cam \
     --intrinsics outputs/camera_calib/gripper_cam/intrinsics.json \
     --dataset dataset/mahjong_isaac/tray_round --episode 0 --frame <frame>
   ```

### 4.3 AR 預覽（實驗中）

在 iPhone 或 iPad 上用 AR Quick Look，把模擬的回合以 1:1 疊在真實燈箱裡播放，實體手臂動之前先看手臂會掃過哪裡、會不會撞到 C920 支架、燈箱牆面或線材。AR 對位只有 cm 等級，適合看碰撞和空間，不適合擺牌或對齊相機；那兩件事用 [4.2 相機對照](#42-相機對照)。

2026-10-02 用 RackOne 的一個 Newton 回合（seed 0，成功，25 秒，30 fps）做成兩個 USDZ，macOS 的 `usdchecker --arkit` 都通過；在 iPhone 上的效果還沒試：

| 檔案                  | 內容                                             | 大小   |
| --------------------- | ------------------------------------------------ | ------ |
| `rack_one_full.usdz`  | 整個燈箱場景，不含桌子、地板、燈光與相機         | 7.3 MB |
| `rack_one_ghost.usdz` | 只有手臂、牌和牌架，材質半透明，疊在真實燈箱裡看 | 7.2 MB |

- 場景是 Z 軸朝上、以 m 為單位；USDZ 改成 Y 軸朝上、以 cm 為單位，也就是 USDZ 沒讀這兩項設定時的預設值，並下移 60 cm，讓燈箱底板而不是底下的桌子落在 AR 偵測到的平面上。
- 位置要用手勢拖，以手臂底座對齊實體底座。AR Quick Look 能把模型錨定在一張實體圖片上，但這是 Apple 的 `preliminary` 擴充，沒有完整的公開規格，還沒試過。
- 只能用 Newton 錄的回合：`record.py` 目前只錄牌架類的 task（`rack --task` 的四個）。Isaac Lab 的 HDF5 和訓練出來的 policy 的 rollout 還不能轉。

**相關檔案**

- `src/env/lightbox/newton/record.py`：跑 scripted policy，把每個剛體每幀的位姿存成 `.npz`。
- `scripts/replay/build_replay_stage.py`：把 `.npz` 打包成帶動畫的 USD。
- `scripts/replay/replay_to_usdz.py`：把上面的 USD 轉成 AR Quick Look 用的 USDZ；`--ghost` 只留手臂、牌和牌架。依 PEP 723 標頭用 `uv run` 執行。

**指令**

1. 在本機 Newton CPU image 錄一個回合，約 10 秒：

   ```sh
   docker run --rm --cpus 4 --memory 8g -v "$PWD:/workspace:ro" \
     -v "$PWD/outputs/ar/rec:/out" -v isaaclab-cpu-cache:/root/.cache \
     -w /workspace -e PYTHONPATH=/workspace/src isaaclab3-newton-cpu:c9f9e22 \
     /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.record \
     --task rack_one --episodes 1 --seed 0 --fps 30 --out /out
   ```

2. 打包成帶動畫的 USD，再轉成 USDZ 並檢查：

   ```sh
   uv run scripts/replay/build_replay_stage.py --out outputs/ar/bundle \
     outputs/ar/rec/rack_one_seed0_ep0.npz
   uv run scripts/replay/replay_to_usdz.py outputs/ar/bundle/replay/replay.usdc \
     --out outputs/ar/rack_one_ghost.usdz --ghost
   usdchecker --arkit outputs/ar/rack_one_ghost.usdz
   ```

3. 把 USDZ AirDrop 到 iPhone 或 iPad，點開後切到「AR」，放到燈箱底板上。

### 4.4 實機評估（尚未實作）

用訓練好的 checkpoint 驅動實體 SO-100，在燈箱裡跑同樣的任務。repository 裡還沒有這部分的程式，也還沒有指令。

**相關檔案**

- `courses/sim-to-real-so-101/mac/so_eval_remote.py`：可以參考的實機評估程式。它在實體 SO-100 或 SO-101 上評估遠端的 GR00T policy，policy 和連線方式跟麻將不同，但以下安全機制應該沿用：
  - 沒有 `--dry_run` 時，必須設定每步的移動上限 `--robot.max_relative_target`；
  - `--dry_run` 只查詢 policy、記錄規劃的動作，手臂不動；
  - 來回延遲超過 `--max_latency_s` 的 chunk 直接丟掉，因為它是根據過時的 observation 規劃的；
  - 連續失敗 N 次時手臂回到原位；
  - 超過 `--episode_time_s` 就停止，並寫出 JSON 摘要。
- `src/data/sim_to_lerobot.py`：資料集的單位是度數、夾爪 0 到 100。`so_eval_remote.py` 要求 `--robot.use_degrees=false`，那是課程資料集的單位；麻將的 checkpoint 要用 `use_degrees=true`，跟 `hold_pose.py` 一樣。

**指令**

還沒有。

## 其他相關檔案

| 類別           | 路徑                                                                                     | 內容                                                                                                                  |
| -------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| 麻將牌         | [`assets/objects/mahjong/`](../../assets/objects/mahjong/README_zh_hant.md)              | 42 種牌面與 144 張牌的 USD；場景用 `red_zhong.usdc` 和 `tiles/` 下的單張牌                                            |
| 托盤           | `assets/objects/tray/`                                                                   | 牌形（`rect_5x3mm`）和圓形（`round_5mm`）托盤的 STL 與 USD                                                            |
| 牌架           | `assets/objects/rack/`                                                                   | 麻將牌架的 STL 與 USD                                                                                                 |
| 場景           | [`assets/scenes/lightbox/`](../../assets/scenes/lightbox/README_zh_hant.md)              | 燈箱、泡棉墊，以及各任務的場景 USD                                                                                    |
| Isaac Lab 資產 | `assets/scenes/lightbox/lab/`                                                            | 靜態場景（`env_open`、`env_rack`）、手臂、牌、托盤的 wrapper，以及各任務的 `layout.json`                              |
| 產生腳本       | [`scripts/`](../../scripts/README_zh_hant.md)                                            | `mahjong/rebuild_mahjong.py`（牌）、`lightbox/build_trays.py`、`lightbox/build_rack.py`、`lightbox/build_lightbox.py` |
| Isaac Lab task | `src/env/lightbox/isaaclab/`                                                             | `__init__.py` 註冊、`env_cfg.py` 環境設定、`layout.py` 讀配置                                                         |
| 場景檢查       | `src/env/lightbox/isaaclab/`                                                             | `smoke.py` 檢查靜置時的漂移、`check_kinematics.py` 比對 link 位姿和 IK model 的 FK                                    |
| Newton         | `src/env/lightbox/newton/`                                                               | `scene.py` 場景與 viewer、`record_*.py` 錄 npz                                                                        |
| 建置紀錄       | [`src/env/lightbox/notes/`](../../src/env/lightbox/notes/2026-10-01-isaaclab-bringup.md) | Isaac Lab 任務的建置過程、問題與解法                                                                                  |
