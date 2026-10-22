# v0 燈箱：場景、任務與流程

> [!NOTE]
> 這份是中文的實驗紀錄。各實驗的摘要與索引見 [麻將實驗](README_zh_hant.md)（[English](README.md)）。

## 場景與任務

### 模擬環境

| 環境      | 程式                                    | 物理                                          | 執行在                                                         | 用途                                                          |
| --------- | --------------------------------------- | --------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------- |
| Newton    | `archive/v0/src/env/lightbox/newton/`   | Newton 的 MuJoCo solver（CPU）                | 本機 Docker                                                    | scripted policy、Viser viewer、錄 LeRobot dataset             |
| Isaac Lab | `archive/v0/src/env/lightbox/isaaclab/` | PhysX，或 Newton MuJoCo-Warp（`physics=` 選） | 本機 Docker（Newton、CPU），或 SkyPilot 雲端 GPU（PhysX、RTX） | gym task、平行環境、在 Isaac Lab 跑 Newton 的 scripted policy |

兩邊共用 `archive/v0/assets/scenes/lightbox/` 的場景與 `lab/layout.json` 的配置，Isaac Lab 的 scripted runner 直接沿用 Newton 版的 policy。

### 麻將牌

場景用的牌來自 [`assets/objects/mahjong/`](../../assets/objects/mahjong/README_zh_hant.md)：一副台灣麻將，共 144 張、42 種牌面。資產 ID 是 `tiles/<ID>.usda` 的檔名，也是 `archive/v0/assets/scenes/lightbox/lab/layout.json` 裡的牌名。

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

暫時擱置的 task 放在 `archive/v0/src/env/lightbox/isaaclab/shelved/`，要另外 import 才會註冊；它們需要辨識牌面：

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

Pick、Sequence 要分辨一萬、二萬、三萬，以及當干擾牌的二筒、二索；ReachRandom 也要依指令從這幾張牌裡找出目標。訓練 policy 之前，先把相機畫面轉成 policy 實際收到的樣子，用肉眼確認牌面還分得出來；人眼都分不出來，換哪個模型都學不會，要先調相機。托盤、立牌、牌架的 task 只用紅中、青發，靠顏色就分得開，不需要這項檢查。

LeRobot 0.6.1 各 policy 對 640 × 480 相機畫面的前處理（`lerobot/policies/common/vla_utils.py`）：

| Policy     | Policy 收到的影像                               | 前處理                                                                                                  |
| ---------- | ----------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| ACT        | 640 × 480，不縮放                               | 無                                                                                                      |
| pi0、pi0.5 | 縮到 224 × 168，上下各補 28 px 黑邊成 224 × 224 | `resize_with_pad_torch`（照抄 openpi）：`F.interpolate` bilinear、`align_corners=False`，不做 antialias |
| SmolVLA    | 縮到 512 × 384，上方補 128 px 黑邊成 512 × 512  | `resize_with_pad`：同樣是不做 antialias 的 bilinear，黑邊補在上方和左側                                 |

不做 antialias 時，每個輸出像素只內插周圍 2 × 2 個來源像素；640 縮到 224 是 2.86 倍，細筆畫會斷開，落在取樣點之間的甚至整條消失。ffmpeg 和 PIL 的縮放預設會做面積平均，筆畫變成淡淡的灰塊，看起來和 policy 收到的不一樣。所以用 `src/data/policy_view.py` 檢查，它直接呼叫 LeRobot 的這兩個函式，解析度也讀 LeRobot 的 config 預設值。

**指令**

1. 錄下兩台相機的畫面。本機用 Newton 錄 ReachRandom（每回合一個 npz），雲端用 Isaac Lab 錄 Pick 的影片再拉回本機：

   ```sh
   OUT_DIR=outputs/tile_check/reach archive/v0/scripts/newton/record_reach.sh --task random --episodes 3

   cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.scripted \
     --task Mahjong-Pick-SO101-v0 --num_envs 4 --video_dir outputs/tile_check/pick
   cloud/skypilot/isaaclab/lab.sh pull outputs/tile_check/pick outputs/tile_check/pick
   ffmpeg -i outputs/tile_check/pick/env0_side_cam.mp4 -vf "select=eq(n\,0)" \
     -frames:v 1 outputs/tile_check/pick/env0_side_cam_f0.png
   ```

2. 轉成 policy 收到的影像，另存一份用 nearest neighbor 放大 3 倍的方便看（`--zoom`）。`side_cam` 取第 0 幀，牌都還在墊子上；`gripper_cam` 取夾爪接近牌、牌面還在畫面裡的那幀：

   ```sh
   uv run python src/data/policy_view.py \
     --npz outputs/tile_check/reach/reach_random_seed0_ep000.npz --frames 0 \
     --policy pi0 smolvla --out outputs/tile_check/view
   uv run python src/data/policy_view.py outputs/tile_check/pick/env0_side_cam_f0.png \
     --out outputs/tile_check/view
   ```

   `--key image_gripper_cam` 改看 wrist 相機；`--crop X0 Y0 X1 Y1` 先裁切再前處理，用來試裁切的效果。

3. 依結果決定下一步：

   | 結果                                    | 下一步                                                                                             |
   | --------------------------------------- | -------------------------------------------------------------------------------------------------- |
   | 兩台相機都看得出是哪張牌                | 直接訓練                                                                                           |
   | 勉強分得出，或只有 `gripper_cam` 分得出 | 比較各牌在 vision encoder 裡的 embedding 相似度，或做 linear probe；SmolVLA 預設凍結 VLM，特別需要 |
   | 都分不出                                | 先調相機位置、提高解析度或裁切畫面，再重新檢查                                                     |

**2026-10-03 的結果（本機 Newton 渲染，相機為校正後的視角與位置）**

ReachRandom 場景的七張牌（一萬、二萬、三萬、二筒、二索、紅中、青發）隨機擺 6 種，由 Newton 的 `SensorTiledCamera` 渲染 `side_cam`，再依牌的位姿投影到畫面上，逐張裁出牌面比較；`gripper_cam` 用 `record_reach` 錄的 3 回合。Pick、Sequence 的五張牌是這七張的一部分，在墊子上的擺法相同。

| 輸入                               | 牌面外接框（px） | `side_cam` 上能分辨的牌                                                                                       |
| ---------------------------------- | ---------------- | ------------------------------------------------------------------------------------------------------------- |
| ACT，640 × 480                     | 35.8 到 74.1     | 七張都可以，一、二、三萬的筆畫數都算得出                                                                      |
| SmolVLA，512 × 384                 | 28.6 到 59.3     | 七張都可以                                                                                                    |
| pi0、pi0.5，224 × 168              | 12.5 到 25.9     | 花色和三元牌分得開，一萬大致可以；二萬的兩橫約 4/6 種擺法看得到，三萬只有 1 到 2 種看得出三橫，其餘和二萬難分 |
| pi0、pi0.5，先裁成包住墊子的正方形 | 17.7 到 36.6     | 二萬 6/6、三萬約 4/6 種擺法看得出筆畫數                                                                       |

- 外接框是牌面四角投影後的外接矩形，中位數依序約 57、46、20、28 px。
- `gripper_cam` 靠近牌時牌面佔畫面一大塊，在 pi0 的 224 × 224 裡萬子也清楚。但手臂在 READY 時它只看得到一兩張牌，要找出目標牌得靠 `side_cam`。
- 包住墊子的正方形約 454 px，`side_cam` 裡是 `--crop 67 30 520 484`（下緣超出畫面 4 px，補黑）。縮到 224 × 224 不必補邊，牌面放大約 1.41 倍。
- Newton 的渲染只有一盞向下的光源、畫面偏暗，也沒有 RTX 的 DLAA；牌面多少像素由相機幾何決定，可以沿用，但對比和鋸齒會和 RTX 資料集不同，雲端錄好 Pick 後要再用上面的指令看一次。
- 用 pi0、pi0.5 做要分辨萬子的 task（ReachRandom、Pick、Sequence）時，`side_cam` 在 224 下不夠可靠。可以在轉成資料集時先把 `side_cam` 裁到墊子（評估時 server 也要同樣裁切）、改用 SmolVLA，或讓 policy 靠 `gripper_cam` 近看確認；都還沒實作。
- 更早之前（相機調整位置前、用 ffmpeg 縮放）以 TrayRect 資料集第 0 回合第 0 幀試過：紅中在墊子遠端的角落，`side_cam` 縮到 224 × 168 後牌面約 15 px 寬，只看得出一個紅色字形。

## 流程

從 Isaac Lab 的 scripted policy 蒐集示範、訓練 policy、回到 Isaac Lab 評估，最後到實體手臂上測試。下面的大項依執行順序編號，每個子項各有一個段落，列出相關檔案與指令。

兩個 Python 環境（Isaac Lab 的 uv 專案和 repository 的 uv 專案）不互相 import，只透過檔案或 WebSocket 交換資料（見[依賴衝突](../../../README_zh_hant.md#lerobot-與-isaac-lab-的依賴衝突)）。虛線箭頭是選用或還沒實作的步驟，虛線框是還沒實作的子項。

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
    jointcal["4.1 關節校正<br/>so_follower_home.py"]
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

| 大項                                             | 子項                                                                  | uv 專案                    | 執行在                        |
| ------------------------------------------------ | --------------------------------------------------------------------- | -------------------------- | ----------------------------- |
| [1. 資料蒐集](v0_pipeline_zh_hant.md#1-資料蒐集) | [1.1 Scripted policy](v0_pipeline_zh_hant.md#11-scripted-policy)      | Isaac Lab                  | `isaaclab` 叢集               |
|                                                  | [1.2 DART 雜訊（選用）](v0_pipeline_zh_hant.md#12-dart-雜訊選用)      | Isaac Lab                  | `isaaclab` 叢集               |
|                                                  | [1.3 錄製 HDF5](v0_pipeline_zh_hant.md#13-錄製-hdf5)                  | Isaac Lab                  | `isaaclab` 叢集               |
|                                                  | [1.4 轉換](v0_pipeline_zh_hant.md#14-轉換)                            | repository                 | `isaaclab` 叢集               |
|                                                  | [1.5 LeRobot 資料集](v0_pipeline_zh_hant.md#15-lerobot-資料集)        | repository                 | 本機                          |
| [2. 訓練](v0_pipeline_zh_hant.md#2-訓練)         | [2.1 訓練 ACT](v0_pipeline_zh_hant.md#21-訓練-act)                    | repository                 | `act-mahjong` 叢集            |
|                                                  | [2.2 Checkpoint](v0_pipeline_zh_hant.md#22-checkpoint)                | repository                 | 本機                          |
|                                                  | [2.3 pi0.5 的完整流程](v0_pipeline_zh_hant.md#23-pi05-的完整流程)     | repository                 | `pi05-reach`、`isaaclab` 叢集 |
| [3. 模擬評估](v0_pipeline_zh_hant.md#3-模擬評估) | [3.1 lerobot-eval](v0_pipeline_zh_hant.md#31-lerobot-eval)            | repository                 | `isaaclab` 叢集               |
|                                                  | [3.2 任務 server](v0_pipeline_zh_hant.md#32-任務-server)              | Isaac Lab                  | `isaaclab` 叢集               |
|                                                  | [3.3 評估結果](v0_eval_act_smolvla_zh_hant.md)                        | 無                         | 本機                          |
| [4. 實機](real_robot_zh_hant.md)                 | [4.1 關節校正](real_robot_zh_hant.md#41-關節校正)                     | PEP 723 script、repository | 本機，接實體手臂              |
|                                                  | [4.2 相機對照](real_robot_zh_hant.md#42-相機對照)                     | PEP 723 script、repository | 本機，接實體相機與手臂        |
|                                                  | [4.3 AR 預覽（實驗中）](real_robot_zh_hant.md#43-ar-預覽實驗中)       | PEP 723 script、Docker     | 本機，加 iPhone 或 iPad       |
|                                                  | [4.4 實機評估（尚未實作）](real_robot_zh_hant.md#44-實機評估尚未實作) | repository                 | 本機，接實體相機與手臂        |

## 其他相關檔案

| 類別           | 路徑                                                                                                           | 內容                                                                                                                  |
| -------------- | -------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| 麻將牌         | [`assets/objects/mahjong/`](../../assets/objects/mahjong/README_zh_hant.md)                                    | 42 種牌面與 144 張牌的 USD；場景用 `red_zhong.usdc` 和 `tiles/` 下的單張牌                                            |
| 托盤           | `assets/objects/tray/`                                                                                         | 牌形（`rect_5x3mm`）和圓形（`round_5mm`）托盤的 STL 與 USD                                                            |
| 牌架           | `assets/objects/rack/`                                                                                         | 麻將牌架的 STL 與 USD                                                                                                 |
| 場景           | [`archive/v0/assets/scenes/lightbox/`](../../archive/v0/assets/scenes/lightbox/README_zh_hant.md)              | 燈箱、泡棉墊，以及各任務的場景 USD                                                                                    |
| Isaac Lab 資產 | `archive/v0/assets/scenes/lightbox/lab/`                                                                       | 靜態場景（`env_open`、`env_rack`）、牌、托盤的 wrapper，以及各任務的 `layout.json`                                    |
| 產生腳本       | [`scripts/`](../../scripts/README_zh_hant.md)                                                                  | `mahjong/rebuild_mahjong.py`（牌）、`lightbox/build_trays.py`、`lightbox/build_rack.py`、`lightbox/build_lightbox.py` |
| Isaac Lab task | `archive/v0/src/env/lightbox/isaaclab/`                                                                        | `__init__.py` 註冊、`env_cfg.py` 環境設定、`layout.py` 讀配置                                                         |
| 場景檢查       | `archive/v0/src/env/lightbox/isaaclab/`                                                                        | `smoke.py` 檢查靜置時的漂移、`check_kinematics.py` 比對 link 位姿和 IK model 的 FK                                    |
| Newton         | `archive/v0/src/env/lightbox/newton/`                                                                          | `scene.py` 場景與 viewer、`record_*.py` 錄 npz                                                                        |
| 建置紀錄       | [`archive/v0/src/env/lightbox/notes/`](../../archive/v0/src/env/lightbox/notes/2026-10-01-isaaclab-bringup.md) | Isaac Lab 任務的建置過程、問題與解法                                                                                  |
