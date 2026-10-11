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
   OUT_DIR=outputs/tile_check/reach scripts/newton/record_reach.sh --task random --episodes 3

   skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.scripted \
     --task Mahjong-Pick-SO101-v0 --num_envs 4 --video_dir outputs/tile_check/pick
   skypilot/isaaclab/lab.sh pull outputs/tile_check/pick outputs/tile_check/pick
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

| 大項                       | 子項                                             | uv 專案                    | 執行在                        |
| -------------------------- | ------------------------------------------------ | -------------------------- | ----------------------------- |
| [1. 資料蒐集](#1-資料蒐集) | [1.1 Scripted policy](#11-scripted-policy)       | Isaac Lab                  | `isaaclab` 叢集               |
|                            | [1.2 DART 雜訊（選用）](#12-dart-雜訊選用)       | Isaac Lab                  | `isaaclab` 叢集               |
|                            | [1.3 錄製 HDF5](#13-錄製-hdf5)                   | Isaac Lab                  | `isaaclab` 叢集               |
|                            | [1.4 轉換](#14-轉換)                             | repository                 | `isaaclab` 叢集               |
|                            | [1.5 LeRobot 資料集](#15-lerobot-資料集)         | repository                 | 本機                          |
| [2. 訓練](#2-訓練)         | [2.1 訓練 ACT](#21-訓練-act)                     | repository                 | `act-mahjong` 叢集            |
|                            | [2.2 Checkpoint](#22-checkpoint)                 | repository                 | 本機                          |
|                            | [2.3 pi0.5 的完整流程](#23-pi05-的完整流程)      | repository                 | `pi05-reach`、`isaaclab` 叢集 |
| [3. 模擬評估](#3-模擬評估) | [3.1 lerobot-eval](#31-lerobot-eval)             | repository                 | `isaaclab` 叢集               |
|                            | [3.2 任務 server](#32-任務-server)               | Isaac Lab                  | `isaaclab` 叢集               |
|                            | [3.3 評估結果](#33-評估結果)                     | 無                         | 本機                          |
| [4. 實機](#4-實機)         | [4.1 關節校正](#41-關節校正)                     | PEP 723 script、repository | 本機，接實體手臂              |
|                            | [4.2 相機對照](#42-相機對照)                     | PEP 723 script、repository | 本機，接實體相機與手臂        |
|                            | [4.3 AR 預覽（實驗中）](#43-ar-預覽實驗中)       | PEP 723 script、Docker     | 本機，加 iPhone 或 iPad       |
|                            | [4.4 實機評估（尚未實作）](#44-實機評估尚未實作) | repository                 | 本機，接實體相機與手臂        |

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
- 表中是 2026-10-03 收窄[關節範圍](../../assets/robots/so_follower/README_zh_hant.md#關節範圍)之前的結果。收窄之後，自寫模擬每個 task 跑 20 回合：三個 Reach 和兩個 Tray 仍是 20/20，Stand 降到 15/20、RackOne 3/20、RackTwo 0/20，因為它們立牌時同時用到超過 ±85° 的 `elbow_flex` 和超過 ±150° 的 `wrist_roll`。同一天換成由網格算出的連桿慣量，並關閉 MuJoCo 的 midphase（繞過 Newton 的 BVH bug，見[紀錄](../../src/env/lightbox/notes/2026-10-03-gripper-inertia-and-midphase.md)）之後，三個 Reach 和兩個 Tray 仍是 20/20，Stand 12/20、RackOne 5/20、RackTwo 0/20。再把夾爪、托盤和牌架的摩擦改成 PLA 文獻值（靜 0.25、動 0.2）之後，三個 Reach 和兩個 Tray 仍是 20/20，Stand 15/20、RackOne 3/20、RackTwo 0/20。接著修改立牌動作讓它留在收窄後的範圍內（放開牌後不再往手臂方向退出、先轉到零點姿勢再回預備姿勢，見[把牌立起來](../../assets/scenes/lightbox/README_zh_hant.md#把牌立起來)），2026-10-03 所有 task（含擱置的 Pick、Sequence）在 seed 0 都是 20/20；seed 1 每個 task 跑 30 回合，除了 RackTwo 29/30（牌架旁的一張牌兩次沒夾到），其餘都是 30/30。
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

#### Domain randomization（選用，Reach task）

`scripted.py` 的 `--randomize` 在錄資料時打開 domain randomization，預設關閉，只開放三個 Reach task。依 group 開，逗號分隔，例如 `--randomize camera,arm`，或 `--randomize all`。`record_dataset.py` 會把它原樣轉給 `scripted.py`。取樣在 `src/env/lightbox/domain_randomization.py`，套用在 `scripted.py` 的 `randomize()`。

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
skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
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
- `dataset/mahjong_isaac/reach_random_1k/`：ReachRandom 1,000 回合、77,707 幀，每回合一種新擺法、隨機指定目標，無 DR。用兩台 RTX 4090 平行錄製（seed 100 起與 seed 200 起各 500 回合，`reach_random_1k_a`、`_b`），避開評估用的 seed 1000 起；1,000 回合的懸停姿勢兩兩不同。在本機用 `lerobot-edit-dataset` 合併後，上傳到 HF Hub 的私有資料集 [tc-huang/mahjong_reach_random_1k](https://huggingface.co/datasets/tc-huang/mahjong_reach_random_1k)，授權 CC BY-SA 4.0（畫面裡有牌面圖案，見 `assets/objects/mahjong/ARTWORK_NOTICE.md`），卡片附原作者標示。2026-10-04 錄製共約 2.7 小時、約 $2.7，包含驅動太舊而換掉的主機，以及一台慢了 5 倍以上、中途換掉的 RTX 4090。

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

### 2.3 pi0.5 的完整流程

從訓練到評估，照抄就能跑。指令都在 repository 根目錄執行。事前準備：`.env` 裡要有 `HF_TOKEN`，它的帳號要接受過 `google/paligemma-3b-pt-224` 的授權、能寫入要上傳的 repo；W&B 用 `uv run wandb login` 登入過即可。設定的理由、速度與費用見[評估結果](#2026-10-05pi05-跑-reachrandom1000-回合)。

**1. 訓練**（約 4.6 小時、約 $10）

```sh
skypilot/launch.sh -c pi05-reach -i 10 --down skypilot/train_pi05.yaml \
  --env HUB_REPO=tc-huang/pi05_mahjong_reach_random_1k
```

- `skypilot/launch.sh` 只傳 task 要的 `HF_TOKEN` 與 `WANDB_API_KEY`，見 [skypilot](../../skypilot/README_zh_hant.md)。
- 資料集由 pod 從 Hub 的 `DATASET_REPO`（預設 `tc-huang/mahjong_reach_random_1k`）下載，不從本機上傳：pod 上 0.9 GB 只要約 16 秒，從家用網路上傳到歐洲的 pod 則要 45 分鐘以上。只在本機的資料集先用 `src/data/push_to_hub.py` 推成私有 dataset。
- 指令會一直顯示 log；按 Ctrl+C 只停止顯示，訓練照跑。之後用 `sky logs pi05-reach` 再看，或打開 log 開頭印出的 W&B 連結。
- 每 4,000 步的 checkpoint 存好後就推到 Hub 的 `step-<步數>` branch，最後一個也放在 `main`。訓練結束、閒置 10 分鐘後叢集自動刪除。
- 改步數時，cosine 衰減的長度要一起改：`--env TRAIN_ARGS="--steps=20000 --policy.scheduler_decay_steps=20000"`。

**2. 評估**（約 45 分鐘、約 $0.6）

```sh
ACCEPT_EULA=Y UP_GPUS=RTX6000-Ada:1 skypilot/isaaclab/lab.sh up
skypilot/isaaclab/lab.sh eval hf:tc-huang/pi05_mahjong_reach_random_1k@step-012000 \
  Mahjong-ReachRandom-SO101-v0 --num_envs 25 --n_episodes 50 --viz none \
  --eval_arg=--policy.n_action_steps=10 --eval_arg=--policy.compile_model=false
skypilot/isaaclab/lab.sh down
```

- 2026-10-05 以前的 `serve.py` 在一次評估的第二批以後，會把牌放回場景的預設位置（排成一直線），那時要把 50 回合分成兩次、每次一批來跑；已修正，見[重新評估](#重新評估每批都放在第一批)。

- `hf:<repo>@<branch>` 讓 pod 直接從 Hub 下載 checkpoint（16.6 GB 約 40 秒），不經過本機；本機從 Hub 下載同一份花了 3.5 小時。
- 結果拉回 `outputs/eval/<task>_<UTC 時間>/`，結束時印出成功率。
- 一定要指定 `UP_GPUS`：fp32 的 pi0.5 權重 16.6 GB，加上 25 個環境要 48 GB 的卡，而 `lab.yaml` 預設挑最便宜的，可能挑到 24 GB 的 RTX 3090。RTX 6000 Ada 沒有空機時，改試 `RTXA6000:1` 或 `L40S:1`；RunPod 的 A40 常遇到太舊的驅動。
- 評完立刻 `down`：`lab.yaml` 閒置 20 分鐘才會自動關機。
- 評估中途斷線時，job 仍在 pod 上跑；等它結束後用 `skypilot/isaaclab/lab.sh pull outputs/eval/<dir> outputs/eval/<dir>` 拉回結果。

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

1. `lab.sh push` 把 checkpoint 同步到 pod 上的同一個路徑；checkpoint 被 git 忽略，`sky exec` 不會同步它。checkpoint 若在 Hugging Face Hub 上，改傳 `hf:<user>/<repo>@<branch>`，pod 會直接從 Hub 下載到 `outputs/hub/` 下，不經過本機；`.env` 的 `HF_TOKEN` 經 stdin 傳過去，用來讀私有 repo。大型 checkpoint（例如 16.6 GB 的 pi0.5）一定要這樣做，見 [2.3](#23-pi05-的完整流程)。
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

#### 2026-10-04：ACT 跑 ReachSingle

用 `dataset/mahjong_isaac/reach_single`（無 DR，100 回合）訓練 ACT，設定是 LeRobot 預設（ResNet-18、chunk 100、batch 8、lr 1e-5），共 40,000 步，每 5,000 步存一次 checkpoint。在 Isaac Lab（PhysX、RTX，headless）評估，`--num_envs 25`、50 回合，seed 從 1000 開始，並開 temporal ensembling（`n_action_steps=1`、`temporal_ensemble_coeff=0.01`）。評完 20,000 步就停止，30,000 與 40,000 步沒有評估。

| Checkpoint | 訓練 loss | 成功          | 失敗的回合                                        | Rollout 時間 |
| ---------- | --------- | ------------- | ------------------------------------------------- | ------------ |
| 10,000 步  | 0.131     | 49/50（98 %） | 9                                                 | 14.4 分鐘    |
| 20,000 步  | 0.067     | 37/50（74 %） | 2、11、21、27、30、31、33、35、36、45、46、47、48 | 21.4 分鐘    |

- 兩個 checkpoint 用同一組 seed，牌的擺放相同，可以直接比較。
- 20,000 步的失敗有 10 個在第二批（第 25 到 49 回合），第一批只有 3 個。同一個 checkpoint 兩批差這麼多，可能有評估端的原因（例如第二批的 reset），還沒查。
- loss 從 10,000 到 40,000 步一路下降（0.131、0.067、0.046、0.036），成功率卻在 20,000 步就下降了，所以不能用 loss 挑 checkpoint。
- 模型在 `outputs/lerobot/act_20261003_151039/checkpoints/<步數>/pretrained_model`（5,000 到 40,000 步，只下載了 `pretrained_model`）；最後一個 checkpoint 另外存在 W&B artifact `act_20261003_151039:v0`。評估結果在 `outputs/eval/Mahjong-ReachSingle-SO101-v0_20261003_165956`（10,000 步）與 `..._171946`（20,000 步）。

耗時與成本，都在 RunPod 上，依 log 的時間乘上每小時單價估算（SkyPilot 0.13 的 `sky cost-report` 對這些 RunPod 叢集報錯，無法使用）：

| 項目                    | 機器                           | 時間                                                                                                         | 成本     |
| ----------------------- | ------------------------------ | ------------------------------------------------------------------------------------------------------------ | -------- |
| ACT 訓練（`act-reach`） | A40，加拿大，$0.49/小時        | 共約 98 分鐘：開機與安裝約 3 分鐘、訓練 89.4 分鐘（平均 7.45 步/秒，GPU 記憶體 3.7 GB）、上傳與下載約 6 分鐘 | 約 $0.80 |
| 評估（`eval-act`）      | A40，加拿大，$0.49/小時        | 共約 58 分鐘：開機與 smoke test 約 13 分鐘，兩個 checkpoint 各約 20 與 25 分鐘                               | 約 $0.48 |
| 放棄的兩台訓練機        | RTX PRO 4500，冰島，$0.72/小時 | 安裝套件時下載速度不到 1 MB/秒，分別在約 30 與 13 分鐘後關掉                                                 | 約 $0.52 |
| 合計                    |                                |                                                                                                              | 約 $1.80 |

#### 2026-10-04：SmolVLA 跑 ReachRandom

用 `dataset/mahjong_isaac/reach_random`（無 DR，100 回合，每回合隨機擺牌、指定一張目標牌）從 `lerobot/smolvla_base` 微調 SmolVLA，設定是 LeRobot 預設（凍結 VLM，只訓練 action expert；chunk 50、`n_action_steps` 50、batch 64、lr 1e-4），共 20,000 步，每 5,000 步存一次 checkpoint。`smolvla_base` 預期 `camera1` 到 `camera3` 三個視角，訓練與評估都用 `--rename_map` 把 `side_cam` 對到 `camera1`、`gripper_cam` 對到 `camera2`，`camera3` 沒有輸入。評估方式和 ACT 相同（Isaac Lab、PhysX、RTX，headless，`--num_envs 25`、50 回合，seed 從 1000 開始），不開 temporal ensembling。先評 5,000 與 20,000 步，兩者都低於 20 %，所以 10,000 與 15,000 步沒有評估。

| Checkpoint | 訓練 loss | 成功        | 成功的回合             | Rollout 時間 |
| ---------- | --------- | ----------- | ---------------------- | ------------ |
| 5,000 步   | 0.016     | 2/50（4 %） | 15（一萬）、24（青發） | 20.2 分鐘    |
| 20,000 步  | 0.002     | 2/50（4 %） | 15（一萬）、24（青發） | 19.9 分鐘    |

依目標牌分開：

| 目標牌 | 訓練回合 | 評估回合 | 5,000 步成功 | 20,000 步成功 |
| ------ | -------- | -------- | ------------ | ------------- |
| 紅中   | 10       | 14       | 0            | 0             |
| 一萬   | 9        | 11       | 1            | 1             |
| 二萬   | 14       | 9        | 0            | 0             |
| 青發   | 18       | 5        | 1            | 1             |
| 二索   | 15       | 4        | 0            | 0             |
| 三萬   | 18       | 4        | 0            | 0             |
| 二筒   | 16       | 3        | 0            | 0             |

- `eval_info.json` 不記錄每回合的指令，評估回合的目標牌是用同一個抽樣函式重算的：`ReachEpisode.sample()` 以 `np.random.default_rng(1000 + i)` 抽第 i 回合，目標在最後抽。重算的前 3 回合（二索、紅中、二萬）和本機 server 以 seed 1000 reset 3 個環境時實際給出的指令一致。
- 成功和訓練回合多寡沒有關係：訓練最少的一萬有成功，訓練最多的三萬沒有。
- 兩個 checkpoint 成功的回合完全相同；loss 降到八分之一，行為卻幾乎沒變。
- 前 10 回合的影片長度（幀）：5,000 步是 54、450、55、450、307、450、450、58、450、55；20,000 步是 59、46、402、450、155、450、450、258、450、450。不到 450 幀就結束的都是 `tile_reached()` 判定失敗（手臂停在別張牌上方，或把牌推動）；跑滿 450 幀的是逾時，手臂沒有停在任何一張牌的範圍內。7 張牌隨便挑一張停好，也有約 14 % 會對，4 % 比這還低，所以模型在沒看過的擺法上，多半連「停在某張牌上方」都做不到。

**怎麼查出失敗原因**

查證分三步：先排除評估流程的問題，再用推論實驗確認模型用了哪些輸入，最後回頭對照資料。

1. **排除評估流程。** 這幾項都正常，所以問題在 policy：
   - 同一套評估流程（server、`lerobot-eval`、PhysX + RTX）讓 ACT 在 ReachSingle 拿到 98 %。
   - 評估 log 的設定裡有 `rename_map`，模型收到的是兩台相機的畫面，不是空白影像。
   - Reach 的 server 支援（b426dc9）修好後，本機 server（Newton 物理與渲染，CPU）從錄製時的擺放回放資料集前 3 回合的 action，3 回合都成功（第 47、54、58 步判定成功）。這不是評估用的 PhysX + RTX，只算部分佐證。
2. **用推論實驗確認模型用了哪些輸入。** 影片和統計只看得出「失敗」，看不出「為什麼」，所以在本機（MPS）載入 checkpoint，直接對訓練資料的畫面做推論。每個實驗回答一個問題：
   - **有沒有學會訓練資料？** 用訓練回合的第一幀預測 50 步的 action chunk，和資料集裡錄製的 action 比較（open loop）。差很多代表連訓練資料都沒學好；差很少，問題就在泛化。
   - **有沒有用到指令？** 畫面不變，把指令換成資料集裡其他 6 張牌的指令，看 chunk 的終點（第 50 步的 action）移動多少。幾乎不動就代表忽略指令。
   - **有沒有用到畫面？** 指令不變，把兩台相機的畫面換成另一個回合的（第 e 回合換成第 e + 3 回合的，擺法不同），看終點移動多少。幾乎不動就代表根本不看牌在哪，只輸出一條平均軌跡。
   - **換了畫面之後去哪裡？** 把上一項預測的 chunk，和「提供畫面的那個回合」錄製的 action 比較。如果很接近，就代表模型去的是那個擺法在訓練資料裡的目標牌，不是指令說的那張。

   為了讓預測之間只差在換掉的那個輸入：每次預測前都把 flow matching 的雜訊設成同一個 seed；關節狀態維持原回合的（這 20 回合第一幀的手臂關節狀態完全相同，差 0.00°，資料集沒開 DR，手臂都從零點出發）。角度都是 5 個手臂關節的平均絕對差，單位為度，夾爪不算。

3. **結果。** 訓練資料前 20 回合，每個數字是 20 回合的平均（括號內是最小到最大）：

   | 項目                                            | 5,000 步              | 20,000 步             |
   | ----------------------------------------------- | --------------------- | --------------------- |
   | 和錄製的 action 的差距（open loop，整個 chunk） | 0.84°（0.61 到 1.03） | 0.25°（0.15 到 0.39） |
   | 換指令，終點移動                                | 2.4°（0.9 到 4.3）    | 2.4°（1.0 到 4.2）    |
   | 換畫面，終點移動                                | 13.8°（2.0 到 25.0）  | 13.8°（2.3 到 25.1）  |
   | 換畫面後，離「提供畫面的回合」錄製的終點        | 2.6°（0.5 到 4.9）    | 2.1°（0.1 到 4.5）    |

   對照組：這 20 回合錄製的終點，兩兩平均相差 15.1°，也就是去別的擺法、別的目標，終點大約要移動這麼多。只看提供畫面的回合目標牌和原回合不同的 17 組，換畫面後終點離原回合 13.8°（兩個 checkpoint 相同），離提供畫面的回合 2.9°（5,000 步）與 2.4°（20,000 步），結論一樣。

4. **解讀。**
   - 模型有學會訓練資料，20,000 步的 open loop 差距只有 0.25°。
   - 換指令，終點只動 2.4°，是對照組的六分之一；換畫面，終點動了 13.8°，和對照組相當。
   - 換畫面後，預測幾乎就是提供畫面的那個回合錄製的動作（差 2 到 3°）。也就是看到哪種擺法，就去那種擺法在訓練資料裡的目標牌；指令明明指的是另一張，模型也照樣去。
   - 所以模型背下的是「這種擺法對應這個終點」，指令幾乎沒有作用。
5. **為什麼會這樣：問題在資料。** `ReachEpisode.sample()` 對每張牌連續隨機抽位置與角度，100 個訓練回合的擺法都不一樣，而且每種擺法只配一個目標。所以只靠畫面認出是哪種擺法，就能完全解釋訓練資料，模型沒有理由去讀指令。評估的擺法由 seed 1000 起另外抽出，位置是連續值，幾乎不可能和訓練的擺法相同，背下來的對應就派不上用場，手臂停在沒有牌、或錯的牌的位置。
6. **為什麼不是過擬合。** 5,000 步（約 41 個 epoch）的 open loop 差距還有 0.84°，對指令的反應卻和 20,000 步（約 165 個 epoch）一樣小，評估成功的回合也一樣。這不是練太久造成的，增減步數不會改善。

**限制**

- 推論實驗只用了訓練回合的第一幀。第一幀手臂都在零點，是決定去哪張牌的時候，但不代表整個回合的行為。
- 終點的距離是關節角度的平均差，不是夾爪在空間中的距離。
- 對照組的 15.1° 同時包含擺法與目標的差異，只能當量級參考。
- 4 % 的 2 個成功回合，可能是背下的終點剛好落在目標牌上，沒有逐一驗證。

**改善方向，都還沒做**

- 改資料：同一種擺法錄多個目標，最好 7 張都錄，讓「同樣的畫面、不同的指令、不同的動作」出現在資料裡，模型就必須讀指令。
- 增加擺法的數量，減少背下個別擺法的空間。
- 資料改好後還不行，再考慮解凍視覺編碼器（`freeze_vision_encoder=false`）。
- 重新訓練後，先在本機跑同一個推論實驗，「換指令」的終點移動要接近對照組，再花錢上雲端評估。只要幾分鐘，不用開模擬。

**側邊相機要不要拍到手臂（文獻調查）**

`lerobot-eval` 錄的評估影片就是 `side_cam` 的畫面：server 的 `render` 回傳 `side_cam` 那一幀，640 × 480、30 fps，和 policy 收到的是同一份影像，只錄前 10 回合，沒有 `gripper_cam`。起始姿勢時手臂在畫面外，只露出左上角一小塊；手臂伸到墊子上方時，夾爪從畫面上方進入，看得到夾爪和牌的相對位置（只從 5,000 步評估的 2 個回合確認過，還沒檢查墊子四個角落）。

主要論文的相機配置：

| 論文／資料集             | 相機                                               | 有沒有拍到機器人                                                  |
| ------------------------ | -------------------------------------------------- | ----------------------------------------------------------------- |
| ALOHA／ACT               | 上方、前方各 1 台固定，2 台腕部                    | 有；前方相機轉 90°，拍到更多垂直空間                              |
| DROID                    | 2 台外部（腳架，每個場景重新擺），1 台腕部         | 有；資料蒐集規範把「camera cannot see robot」列為要防止的常見錯誤 |
| π0                       | 每個平台 1 台 base 或 over-the-shoulder，加腕部    | 有                                                                |
| BridgeData V2            | 1 台固定 over-the-shoulder、2 台位置隨機、1 台腕部 | 有；每 50 條軌跡隨機改一次相機位置                                |
| SmolVLA                  | SO100：top 加 wrist；SO101：top 加 side            | 有；論文 Figure 4 的 top 與 side 畫面都看得到手臂                 |
| Diffusion Policy（雙臂） | 2 台場景、2 台腕部                                 | 文中沒有逐一說明                                                  |

- 沒有論文規定一定要拍到手臂，但主流配置都有一台固定的第三人稱相機看得到手臂或夾爪的工作區，再加腕部相機。
- Hsu 等人比較腕部與第三人稱視角：腕部視角的分布外泛化較好；目標一開始不在腕部畫面裡時，第三人稱視角是把夾爪帶到正確位置所必需的；但加入第三人稱視角會讓 policy「overfit to training conditions」，他們用 information bottleneck 壓制第三人稱這一路的資訊。ReachRandom 正是這種情況：起始姿勢時 `gripper_cam` 看不全 7 張牌，需要 `side_cam`，而 SmolVLA 就是靠 `side_cam` 背下擺法。
- Mirage、RoVi-Aug：第三人稱 policy 依賴畫面中機器人的外觀與相機角度，換機器人或換角度就會失效，要用 inpainting 或生成式增強處理。拍到機器人很普遍，但它也是容易過擬合的資訊。
- SmolVLA 預訓練時把各資料集的相機統一成 top、wrist、side，依序改名為 `OBS_IMAGE_1` 到 `OBS_IMAGE_3`；作者發現相機順序不一致對預訓練有害。我們把 `side_cam` 放在 `camera1`（top）、`gripper_cam` 放在 `camera2`（wrist）。`side_cam` 從前上方斜看墊子，接近俯視，但沒拍到手臂本體，和預訓練常見的 top 畫面不完全一樣。

對這次失敗的判斷：

- 相機視角不是主因。推論實驗用的是訓練資料本身的畫面，模型照樣不讀指令；同一組相機下，ACT 在 ReachSingle 有 98 %；模型也確實用到 `side_cam`（換畫面，終點移動 13.8°），問題是拿畫面來背擺法，不是看不懂畫面。
- 但兩者有關：第三人稱視角本來就容易被拿來背訓練條件，每種擺法只配一個目標，等於把這條捷徑送到模型面前。BridgeData V2 與 DROID 刻意變動相機位置，是用多樣性對抗同一個問題，對應到我們的相機 DR。
- 先改資料，相機維持現狀。之後如果失敗變成「選對牌但停不準」，或開相機 DR 後成功率明顯下降，再調整：讓 `side_cam` 拍到夾爪在墊子四個角落的工作範圍，必要時拍到手臂，更接近 SmolVLA 預訓練的 top 視角；調整後用 `src/data/policy_view.py` 確認 512（SmolVLA）與 224（pi0、pi0.5）下牌面還分得出來。

來源（可靠度：1 為同儕審查論文，2 為開發團隊自行發表）：[ALOHA／ACT](https://arxiv.org/abs/2304.13705)（RSS 2023，1，讀全文）、[DROID](https://arxiv.org/abs/2403.12945)（RSS 2024，1，讀全文）、[π0](https://arxiv.org/abs/2410.24164)（Physical Intelligence 技術報告，2，讀全文）、[BridgeData V2](https://arxiv.org/abs/2308.12952)（CoRL 2023，1，只讀了 HTML 全文的摘要，沒有逐字核對）、[SmolVLA](https://arxiv.org/abs/2506.01844)（Hugging Face，2，讀全文與 Figure 4）、[Diffusion Policy](https://arxiv.org/abs/2303.04137)（RSS 2023，1，PDF 抽不出文字，只讀了 HTML 版的摘要）、[Hsu 等人，Vision-Based Manipulators Need to Also See from Their Hands](https://arxiv.org/abs/2203.12677)（ICLR 2022，1，讀全文）、[Mirage](https://arxiv.org/abs/2402.19249)（RSS 2024，1，只讀摘要）、[RoVi-Aug](https://arxiv.org/abs/2409.03403)（CoRL 2024，1，只讀摘要）。

重現推論實驗（本機 MPS，2 個 checkpoint、各 20 回合，約 5 分鐘），結果寫進 `outputs/probe/`：

```sh
ckpt=outputs/lerobot/smolvla_20261003_141834/checkpoints
uv run python src/instruction_probe.py \
  $ckpt/005000/pretrained_model $ckpt/020000/pretrained_model \
  --dataset dataset/mahjong_isaac/reach_random --episodes 20 \
  --rename_map '{"observation.images.side_cam": "observation.images.camera1", "observation.images.gripper_cam": "observation.images.camera2"}' \
  --out outputs/probe/smolvla_20261003_141834_reach_random.json
```

模型在 `outputs/lerobot/smolvla_20261003_141834/checkpoints/<步數>/pretrained_model`（5,000 到 20,000 步，各約 880 MB，只下載了 `pretrained_model`）；最後一個 checkpoint 另外存在 W&B artifact `smolvla_20261003_141834:v0`。評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261003_174212`（5,000 步）與 `..._180931`（20,000 步）；推論實驗的逐回合結果在 `outputs/probe/smolvla_20261003_141834_reach_random.json`。

耗時與成本，估算方式同 ACT：

| 項目                            | 機器                          | 時間                                                                                                            | 成本     |
| ------------------------------- | ----------------------------- | --------------------------------------------------------------------------------------------------------------- | -------- |
| SmolVLA 訓練（`smolvla-reach`） | A100 80GB，加拿大，$1.59/小時 | 共約 193 分鐘：開機與安裝約 6 分鐘、訓練 174.7 分鐘（平均 1.9 步/秒，GPU 記憶體 14.4 GB）、上傳與下載約 12 分鐘 | 約 $5.10 |
| 評估（`eval-smolvla`）          | A40，澳洲，$0.49/小時         | 共約 67 分鐘：開機與安裝約 15 分鐘，兩個 checkpoint 各約 27 與 24 分鐘                                          | 約 $0.55 |
| 推論實驗                        | 本機 MacBook Pro（MPS）       | 約 5 分鐘                                                                                                       | 不另計   |
| 合計                            |                               |                                                                                                                 | 約 $5.65 |

#### 2026-10-04：ACT 跑 ReachFixed，有 DR 與無 DR（本機 MPS）

用 `dataset/mahjong_isaac/reach_fixed` 與 `reach_fixed_dr`（各 100 回合）各訓練一個 ACT，在本機 MacBook Pro（M5 Max，128 GB）的 MPS 上同時跑。兩份資料用同樣的 seed 錄製，同一回合的擺法與懸停姿勢完全相同；DR 版另外抽了相機位置、光線與手臂起點（起點偏離零點最多 ±5°）。設定是 LeRobot 預設（ResNet-18、chunk 100、lr 1e-5），只有 batch 改成 32，共 15,000 步（約 62 個 epoch），每 2,500 步存一次 checkpoint，資料載入 8 個 worker。

- 每步約 2.25 秒，每個訓練 9 小時 22 分。batch 8 時是每秒 2.2 步，換算成每秒樣本數（約 14 到 18）差不多，瓶頸在 MPS 的運算量，加大 batch 沒有變快。每個訓練程序約佔 26 GB 記憶體。
- 15,000 步時兩者的 loss 都約 0.035。
- 本機的 torchcodec 載入失敗，影片解碼退回 pyav；CPU 約 80 % 閒置，不是瓶頸。

**驗證方式（本機，open loop）**

本機沒有 RTX，跑不了 Isaac Sim 的閉環評估，所以用資料集的畫面重播：

1. 在 CPU 上把前 20 個回合的畫面與關節狀態逐幀餵給 checkpoint，開 temporal ensembling（`n_action_steps=1`、`temporal_ensemble_coeff=0.01`，和雲端評估相同），取得每一幀的動作。
2. 在 Newton 的 Docker CPU image 裡，用場景的 MuJoCo 模型（`Kinematics`）把最後一幀的動作換算成 pointer 的位置，和錄製的最後一幀動作換算出的位置比較水平距離。錄製的回合最後 1 秒是懸停，所以這個距離就是「懸停點離錄製位置多遠」，可以直接對照 ReachFixed 的成功半徑 1.2 cm。
3. 兩份資料交叉測試：沒 DR 的模型也看 DR 的畫面，反之亦然。擺法相同，所以量到的是對相機、光線與手臂起點變化的穩定度。

腳本放在這次工作的暫存目錄，沒有放進 repo。

**先校準：這個指標預測不了閉環成功率**

拿 ReachSingle 的 ACT（2026-10-03 那次）在 `reach_single` 前 20 回合上量同一個指標：

| Checkpoint | 平均距離 | 最大距離 | 在 1.2 cm 內 | 雲端閉環成功率 |
| ---------- | -------- | -------- | ------------ | -------------- |
| 10,000 步  | 0.80 cm  | 1.58 cm  | 16/20        | 98 %           |
| 20,000 步  | 0.51 cm  | 1.07 cm  | 20/20        | 74 %           |

20,000 步在訓練回合上背得比較準，閉環卻比較差；10,000 步有 4 回合超出半徑，閉環卻幾乎全對。所以這個指標只能看「訓練資料學會了沒」與「對條件變化穩不穩」，不能用來挑 checkpoint，也看不出對新擺法的泛化。

**結果**

前 20 回合的平均水平距離、落在 1.2 cm 內的回合數，括號內是最大距離：

| Checkpoint | 無 DR 模型，看無 DR 資料 | 無 DR 模型，看 DR 資料 | DR 模型，看 DR 資料   | DR 模型，看無 DR 資料 |
| ---------- | ------------------------ | ---------------------- | --------------------- | --------------------- |
| 2,500 步   | 0.71 cm，19/20（1.3）    | 1.54 cm，7/20（2.8）   | 0.71 cm，20/20（1.2） | 2.11 cm，5/20（5.8）  |
| 5,000 步   | 0.68 cm，16/20（1.4）    | 1.45 cm，9/20（3.3）   | 0.65 cm，19/20（1.3） | 1.98 cm，8/20（5.7）  |
| 7,500 步   | 0.82 cm，15/20（1.6）    | 1.53 cm，11/20（3.4）  | 0.65 cm，17/20（1.7） | 1.86 cm，8/20（5.2）  |
| 10,000 步  | 0.55 cm，20/20（1.1）    | 1.44 cm，10/20（3.8）  | 0.61 cm，18/20（1.2） | 1.82 cm，8/20（5.1）  |
| 12,500 步  | 0.51 cm，19/20（1.2）    | 1.33 cm，10/20（4.1）  | 0.54 cm，20/20（1.2） | 1.63 cm，11/20（5.1） |
| 15,000 步  | 0.53 cm，20/20（1.1）    | 1.39 cm，10/20（3.7）  | 0.50 cm，20/20（1.1） | 1.59 cm，11/20（5.1） |

- 兩個模型都學會了自己的資料，2,500 步起懸停點大多就在半徑內。
- 換到另一份資料，誤差約變成 2.5 到 3 倍，兩個方向差不多。DR 模型沒有比較穩：每種擺法在資料裡只搭配一組條件，100 回合各抽一次 DR，對 DR 空間的取樣太少，模型背的是「擺法加條件」的組合。
- DR 模型看無 DR 資料時，誤差集中在少數回合（15,000 步時第 16 回合 5.1 cm、第 10 回合 4.4 cm、第 14 回合 3.3 cm）。曾懷疑預設光線落在 DR 範圍的邊緣，但無 DR 畫面第一幀的平均亮度（0.56）與紅藍比（1.064）都在 DR 分布的中間（0.517 到 0.589、1.022 到 1.084），這個假設不成立，原因還沒查到。
- 新擺法上的實際成功率要等雲端的 Isaac Sim 閉環評估。

模型在 `outputs/lerobot/act_reach_fixed_mps_20261003_194235/checkpoints/<步數>/` 與 `act_reach_fixed_dr_mps_20261003_194235/`（2,500 到 15,000 步，含 `training_state`）。全部在本機執行，沒有雲端費用。

#### 2026-10-04：SmolVLA 解凍語言模型層，續練 ReachRandom

想知道解凍 VLM 能不能讓模型讀指令，所以從上面那次的 20,000 步 checkpoint 接著練，資料不變：

| 設定        | 值                                                                                              |
| ----------- | ----------------------------------------------------------------------------------------------- |
| 起點        | `smolvla_20261003_141834` 的 20,000 步                                                          |
| 解凍範圍    | `train_expert_only=false`（VLM 的語言模型層與 connector），`freeze_vision_encoder=true`         |
| 學習率      | peak 1e-5；排程自動縮短成 warmup 166 步、cosine 在 5,000 步衰減到 2.5e-6                        |
| 步數、batch | 5,000 步、batch 64，每 1,000 步存一次                                                           |
| 編譯        | `compile_model=true`、`compile_mode=default`（不用預設的 `max-autotune`，避免第一步花太久調校） |
| 可訓練參數  | 3.06 億（凍結時 1.00 億，總共 4.50 億）                                                         |

`lerobot-train` 只讀第一個 `--policy.path`，preset 裡的 `smolvla_base` 會蓋過後面傳入的路徑，所以 `scripts/train_lerobot.sh` 加了 `SMOLVLA_PATH`，指定 SmolVLA 從哪個 checkpoint 開始。這次用 SkyPilot 的暫存 yaml，把 20,000 步的 `pretrained_model` 掛載到 pod 上，再設 `SMOLVLA_PATH`。

- 訓練在美國的 RTX 6000 Ada 上，compile 約 2 分鐘後每秒 1.76 步，5,000 步 53 分鐘，GPU 記憶體 14.5 GB，最終 loss 0.002。
- 本機 probe（同樣前 20 回合）：

  | Checkpoint     | open loop 差距 | 換指令，終點移動 | 換畫面，終點移動 | 換畫面後，離提供畫面的回合錄製的終點 |
  | -------------- | -------------- | ---------------- | ---------------- | ------------------------------------ |
  | 凍結 20,000 步 | 0.25°          | 2.38°            | 13.78°           | 2.06°                                |
  | 解凍 1,000 步  | 0.27°          | 2.38°            | 13.72°           | 2.09°                                |
  | 解凍 3,000 步  | 0.24°          | 2.40°            | 13.77°           | 2.06°                                |
  | 解凍 5,000 步  | 0.23°          | 2.38°            | 13.79°           | 2.06°                                |

- 雲端閉環評估（5,000 步，ReachRandom，50 回合，seed 從 1000 起，評估時關掉 compile）：3/50（6 %），成功的是第 15（一萬）、24（青發）、48（二萬）回合。凍結的 20,000 步是 2/50，成功的正是第 15、24 回合，行為基本上沒變。

**這次的解凍幾乎沒有生效：bf16 吃掉了更新**

比較 20,000 步與解凍 5,000 步的權重：

| 部分               | 參數量  | 相對變化 | 有改變的元素 |
| ------------------ | ------- | -------- | ------------ |
| VLM 語言模型層     | 157.3 M | 1.3e-4   | 1.17 %       |
| connector          | 11.8 M  | 3.2e-3   | 7.55 %       |
| action expert      | 98.2 M  | 2.4e-3   | 7.56 %       |
| 視覺編碼器（凍結） | 86.4 M  | 0        | 0 %          |

- checkpoint 的權重幾乎全是 bfloat16（`smolvlm_with_expert.py` 以 `torch_dtype="bfloat16"` 載入 VLM），訓練時沒有 fp32 的主權重。bf16 只有約 3 位有效數字，權重約 0.02 時，能表示的最小變化約 8e-5；學習率 1e-5 時，AdamW 每步的更新量約 1e-5，大多被四捨五入掉。
- 原本的 20,000 步訓練用 1e-4，更新量夠大，所以有效。之前建議「解凍時把學習率降到 1e-5」，沒有考慮到 bf16，是錯的建議。
- 所以這次只證明了「bf16 下用 1e-5 等於沒解凍」，沒有測到解凍 VLM 的效果。真的要測，要嘛維持 1e-4（預訓練的 VLM 比較容易被練壞），要嘛改程式碼讓 VLM 以 fp32 載入。不過資料沒改的話，我仍預期模型不會讀指令，優先順序還是先改資料。

模型在 `outputs/lerobot/smolvla_20261004_040828/checkpoints/<步數>/pretrained_model`（1,000 到 5,000 步），最後一個 checkpoint 另外存在 W&B artifact `smolvla_20261004_040828:v0`。評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261004_052419`，probe 結果在 `outputs/probe/smolvla_20261004_040828_reach_random.json`。

耗時與成本，估算方式同 ACT：

| 項目                       | 機器                           | 時間                                                                 | 成本     |
| -------------------------- | ------------------------------ | -------------------------------------------------------------------- | -------- |
| 訓練（`smolvla-unfreeze`） | RTX 6000 Ada，美國，$0.84/小時 | 共約 64 分鐘：開機與安裝約 4 分鐘、訓練 53 分鐘、上傳與下載約 7 分鐘 | 約 $0.90 |
| 評估（`eval-unfreeze`）    | A40，加拿大，$0.49/小時        | 共約 42 分鐘：開機與安裝約 15 分鐘、評估約 26 分鐘                   | 約 $0.34 |
| 合計                       |                                |                                                                      | 約 $1.24 |

選 RTX 6000 Ada 而不是 A100，是因為它便宜近一半，48 GB 也放得下；這次的速度（每秒 1.76 步，解凍且有 compile）和上次 A100 凍結時（每秒 1.99 步）相近。加拿大、澳洲、捷克等區域當時都沒有空機，SkyPilot 依序換區，最後在美國開成。

#### 2026-10-04：SmolVLA 用「同一擺法、兩個目標」的資料訓練 ReachRandom

前兩節確認了 SmolVLA 不讀指令，是因為每種擺法只配一個目標。這節用手上現有的資料，驗證「同一擺法、多個目標」能不能讓它讀指令，不用重錄。

**資料**：`reach_random` 與 `reach_fixed` 用同樣的 seed 錄製，`ReachEpisode.sample()` 最後才抽目標，所以兩份同一回合的擺法相同。比對 100 個回合：16 個回合兩份的目標都是二筒，錄製的動作完全相同；其餘 84 個回合起點相同、目標不同。把 `reach_fixed` 去掉那 16 個重複回合，再和 `reach_random` 合併成 `dataset/mahjong_isaac/reach_random_fixed`：184 回合、14,290 幀，84 種擺法各有兩個目標（二筒加另一張），16 種只有二筒。指令分布是二筒 100、其他 6 種共 84。

```sh
uv run lerobot-edit-dataset --repo_id local/reach_fixed --root dataset/mahjong_isaac/reach_fixed \
  --new_repo_id local/reach_fixed_no_dots --new_root <tmp>/reach_fixed_no_dots \
  --operation.type delete_episodes \
  '--operation.episode_indices=[0,6,7,9,10,14,22,26,37,55,62,73,84,91,92,93]'
uv run lerobot-edit-dataset --new_repo_id local/reach_random_fixed \
  --new_root dataset/mahjong_isaac/reach_random_fixed --operation.type merge \
  '--operation.repo_ids=[local/reach_random,local/reach_fixed_no_dots]' \
  '--operation.roots=[dataset/mahjong_isaac/reach_random,<tmp>/reach_fixed_no_dots]'
```

合併後的 `reach_random` 那 100 回合和原始資料逐像素相同；`reach_fixed` 那 84 回合在刪除回合時被重新編碼，畫面平均差 0.001 到 0.002、第 99 百分位 0.016（0 到 1 的尺度），是壓縮雜訊等級，動作完全相同。

**訓練**：從 `smolvla_base` 開始，LeRobot 預設（凍結 VLM、lr 1e-4、batch 64），只有資料不同，10,000 步（184 回合約 45 個 epoch），每 2,000 步存一次，`compile_model=true`、`compile_mode=default`。RunPod 美國的 RTX 6000 Ada，每秒約 1.85 步，訓練 1 小時 38 分，最終 loss 0.004（只用 `reach_random` 的 20,000 步是 0.002）。

**probe：在訓練擺法上，模型會讀指令了**

同樣用 `reach_random` 前 20 回合：

| Checkpoint                     | open loop 差距 | 換指令，終點移動 | 換畫面，終點移動 | 換畫面後，離提供畫面的回合錄製的終點 |
| ------------------------------ | -------------- | ---------------- | ---------------- | ------------------------------------ |
| 只用 `reach_random`，20,000 步 | 0.25°          | 2.38°            | 13.78°           | 2.06°                                |
| 合併資料，2,000 步             | 1.29°          | 6.68°            | 13.28°           | 6.50°                                |
| 合併資料，6,000 步             | 0.54°          | 6.99°            | 13.93°           | 5.83°                                |
| 合併資料，10,000 步            | 0.43°          | 6.96°            | 13.81°           | 5.82°                                |

再拆開看：前 40 回合中目標不是二筒的 31 個擺法，把指令換成二筒，預測的終點落在哪裡（對照是 `reach_fixed` 同一擺法錄製的二筒終點）：

| 項目                                   | 只用 `reach_random`，20,000 步 | 合併資料，10,000 步 |
| -------------------------------------- | ------------------------------ | ------------------- |
| 預測終點離錄製的二筒終點               | 13.74°                         | 0.52°               |
| 預測終點離原本目標的終點               | 3.70°                          | 15.45°              |
| 比較靠近二筒的擺法                     | 2/31                           | 31/31               |
| 換成這個擺法看過的另一個目標，終點移動 | 3.56°                          | 15.23°              |
| 換成這個擺法沒配過的牌，終點移動       | 2.27°                          | 5.67°               |

說「二筒」，原本的模型照樣去原目標；新模型準確地去二筒，31 個擺法全對。所以「同一擺法、多個目標」確實讓模型讀指令。但換成擺法沒配過的牌時只移動 5.7°，訓練資料沒有這些組合的正確終點，本機判斷不了對錯。

**閉環評估：在新擺法上幾乎沒有改善**

Isaac Lab（PhysX、RTX，headless），`--num_envs 25`、50 回合、seed 從 1000 起（和前兩節相同），10,000 步：**4/50（8 %）**，成功的是第 0（二索）、4（二萬）、15（一萬）、24（青發）回合。只用 `reach_random` 時是 2/50。

| 目標牌 | 評估回合 | 成功 |
| ------ | -------- | ---- |
| 紅中   | 14       | 0    |
| 一萬   | 11       | 1    |
| 二萬   | 9        | 1    |
| 青發   | 5        | 1    |
| 二索   | 4        | 1    |
| 三萬   | 4        | 0    |
| 二筒   | 3        | 0    |

- 二筒在全部 100 種訓練擺法都當過目標，在訓練擺法上 31/31 都能準確去二筒，到了新擺法卻是 0/3。模型讀了指令，但「去哪裡」仍是照訓練擺法記住的，沒有學會在新的擺法裡找出指定的牌。
- 失敗方式變了：前 10 回合的影片長度是 354、450、450、450、288、450、404、450、450、450 幀，2 回合成功、1 回合提早被判失敗、7 回合逾時。只用 `reach_random` 時常在 55 幀左右就停在別張牌上方；現在多半沒有停在任何一張牌的範圍內。
- 所以讀指令是必要條件，但不夠：還要擺法夠多，模型才必須學會「依牌面找位置」，而不是記住每個擺法的位置。100 種擺法太少。下一步是在模擬裡錄更多擺法、每種擺法多個目標，照 DROID 的做法每回合隨機抽目標。

模型在 `outputs/lerobot/smolvla_20261004_064232/checkpoints/<步數>/pretrained_model`（2,000 到 10,000 步），最後一個 checkpoint 另外存在 W&B artifact `smolvla_20261004_064232:v0`。評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261004_102951`，probe 結果在 `outputs/probe/smolvla_20261004_064232_reach_random.json`。

**評估機開機的問題**

這次評估開了 5 次機器才成功，都是 RunPod 主機的問題，和 GPU 型號無關：

- RTX 4000 Ada（$0.28/小時）所有區域都沒有空機。
- A40 與 RTX A6000 各一台的驅動是 570.x，`lab.yaml` 安裝時檢查到低於 580.95.05 就中止。這是硬性條件：Isaac Lab 裝的 PyTorch 是 CUDA 13 版，需要 R580 以上的驅動。SkyPilot 開 RunPod 時無法指定驅動版本。
- 兩台加拿大的 A40 下載 `ghcr.io/tc-huang/isaac-lab:3.0.0-rc1` 超過 20 與 35 分鐘都沒啟動，手動換掉。正常的主機 10 到 16 分鐘。
- 最後成功的是澳洲的 RTX 6000 Ada，每步 round trip 約 667 ms、policy 約 211 ms，50 回合的 rollout 14.3 分鐘。

把 image 放進 RunPod 的 network volume 或 template 快取，可以避免每次重新下載，還沒做。

耗時與成本，估算方式同前：

| 項目                     | 機器                                          | 時間                                                               | 成本              |
| ------------------------ | --------------------------------------------- | ------------------------------------------------------------------ | ----------------- |
| 訓練（`smolvla-merged`） | RTX 6000 Ada，美國，$0.84/小時                | 共約 109 分鐘：開機與安裝約 4 分鐘、訓練 98 分鐘、下載約 6 分鐘    | 約 $1.53          |
| 評估（`eval-merged`）    | RTX 6000 Ada，澳洲，$0.84/小時                | 共約 46 分鐘：下載 image 約 16 分鐘、安裝約 8 分鐘、評估約 21 分鐘 | 約 $0.64          |
| 開機失敗的評估機         | A40 兩台、RTX A6000 一台，$0.49 到 $0.53/小時 | 約 12、35、22、18 分鐘；下載 image 期間是否計費不確定              | 約 $0.26 到 $0.73 |
| 合計                     |                                               |                                                                    | 約 $2.4 到 $2.9   |

#### 2026-10-05：pi0.5 跑 ReachRandom（1,000 回合）

用 `dataset/mahjong_isaac/reach_random_1k`（1,000 回合、77,707 幀，每回合一種新擺法、隨機一個目標，無 DR）從 `lerobot/pi05_base` 微調 pi0.5，共 12,000 步。評估方式和前面相同（Isaac Lab、PhysX、RTX，headless，`--num_envs 25`、50 回合，seed 從 1000 開始），另外設 `n_action_steps=10`、關掉 compile：**19/50（38 %）**。同一組評估回合，SmolVLA 是 4 % 到 8 %。後來發現一次跑 50 回合時第二批會被評估流程壓低；兩批各自當成第一批重新評估是 **26/50（52 %）**，見[重新評估](#重新評估每批都放在第一批)。

| 設定        | 值                                                                                                                                                      |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 起點        | `lerobot/pi05_base`，以 `--policy.pretrained_path` 載入，權重與 processor 都從這裡讀                                                                    |
| 凍結        | `freeze_vision_encoder=true`：SigLIP（4.12 億）凍結，Gemma 2B 語言模型與 action expert 訓練；可訓練參數 37.3 億，總共 41.4 億                           |
| 精度        | `dtype=float32`（預設），權重、梯度與 AdamW 狀態都是 fp32；`compile_model=true` 時 LeRobot 讓 matmul 用 TF32                                            |
| 編譯        | `compile_mode=default`，不用預設的 `max-autotune`                                                                                                       |
| 相機        | `side_cam` 先裁到墊子（x 67 到 520、y 30 到 484，下緣超出畫面的 4 px 補黑），再由 pi0.5 自己縮到 224 × 224；`gripper_cam` 不變                          |
| prompt      | tokenizer 長度從 200 改成 80；指令加上離散化的關節狀態約 46 個 token                                                                                    |
| 步數、batch | 12,000 步、batch 16，共 19.2 萬個樣本，約 2.5 個 epoch；lr 峰值 2.5e-5、warmup 1,000 步、cosine 在 12,000 步衰減到 2.5e-6；每 4,000 步存一次 checkpoint |
| 機器        | RunPod 加拿大的 RTX PRO 6000 Blackwell Server Edition（96 GB），`skypilot/train_pi05.yaml`                                                              |

**為什麼這樣設定**

- **不用 bf16。** LeRobot 0.6.1 的 `dtype=bfloat16` 會把 Gemma 與 action expert 的權重本身轉成 bf16（只有視覺部分與 norm 留在 fp32），沒有 fp32 的主權重，和 SmolVLA 解凍時遇到的是同一件事。用 HTTP range request 讀 `pi05_base` 第 9 層的 `q_proj`、`up_proj` 與視覺編碼器的權重，絕對值中位數 0.023 到 0.026；AdamW 每步的更新量要大於該處 bf16 間距的一半才保得住，峰值 lr 2.5e-5 時只有 8 到 9 % 的元素動得了，衰減到 2.5e-6 時剩約 1 %。`pi05_base` 本身存成 fp32。
- **用 LeRobot 內建的 processor 裁切。** 在 `pi05_base` 副本的 `policy_preprocessor.json` 插入 `image_crop_resize_processor`。訓練從 `pretrained_path` 讀 processor，checkpoint 存下同一份，`lerobot-eval` 與 `src/instruction_probe.py` 也從 checkpoint 讀，所以資料集與評估端都不用改。在本機用同一份 JSON 處理一幀，和 `src/data/policy_view.py --crop 67 30 520 484` 逐像素相同。用這份 RTX 資料集的畫面重做[牌面辨識的肉眼檢查](#牌面辨識的肉眼檢查)：不裁切時，墊子遠端的一、二、三萬看不出筆畫數；裁切後大多看得出。先裁切再用有 antialias 的 Lanczos 縮放最清楚，但要改程式，這次沒做。
- **不加 `empty_cameras`。** pi0.5 會把空的相機槽位 mask 掉，加了結果一樣，只是每個樣本多算 256 個 token。
- **凍結視覺編碼器。** 224 × 224 的輸入限制了微調視覺能帶來的好處，模擬畫面也只有 1,000 回合；語言模型負責把指令對應到牌面，要訓練。

**batch 與編譯**

正式訓練前在同一台機器上各跑幾十步比較：

| 設定                                                             | 每步秒數                       | 每秒樣本 | PyTorch 峰值 | nvidia-smi | GPU 使用率 |
| ---------------------------------------------------------------- | ------------------------------ | -------- | ------------ | ---------- | ---------- |
| 編譯、batch 32                                                   | 第一步的 backward 就超出 96 GB |          |              |            |            |
| 編譯、batch 16                                                   | 1.22                           | 13.1     | 72.3 GB      | 85.4 GB    | 100 %      |
| 不編譯、batch 32，`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` 打開 TF32 | 3.39                           | 9.4      | 58.0 GB      | 65.3 GB    | 100 %      |

- 編譯後整個 backward 是一張圖，gradient checkpointing 省不了多少：batch 32 在第一步、AdamW 狀態還沒配置時就用完記憶體。不編譯時 checkpointing 有效，但每秒樣本少約 30 %。
- batch 16 時 GPU 已經滿載，nvidia-smi 也已用到 85 GB，所以不再加大。
- 步數原本照 openpi `pi05_droid_finetune` 的 64 萬個樣本（batch 16 是 40,000 步，約 $30）規劃；LeRobot 文件的 LIBERO 範例是 30,000 步、batch 64，約 7 個 epoch（[pi0.5 文件](https://huggingface.co/docs/lerobot/pi05)，開發團隊自行發表，對應 LeRobot main）。預算是 $13，改成 12,000 步，cosine 跟著縮短。

**訓練過程**

W&B run `team-tc-huang/lerobot/4gb05r0n`：

| 步數   | loss  | lr     |
| ------ | ----- | ------ |
| 200    | 0.347 | 2.5e-6 |
| 1,000  | 0.160 | 2.3e-5 |
| 4,000  | 0.108 | 2.0e-5 |
| 8,000  | 0.060 | 8.4e-6 |
| 10,000 | 0.025 | 4.2e-6 |
| 12,000 | 0.022 | 2.5e-6 |

- lr 是每 200 步的平均，所以第 200 步顯示 warmup 前段的平均值。
- 平均每步 1.34 秒（每秒 12 個樣本），比短測試的 1.22 秒慢約 10 %，原因沒查；正式訓練有開 W&B，短測試沒有。讀資料每步 0.004 秒，GPU 記憶體 72.3 GB。
- W&B 從初始化到結束 16,319 秒（4.53 小時）：載入與編譯約 6 分鐘，每次存 checkpoint 約 2 分鐘。每個 checkpoint 約 42 GB，其中 `pretrained_model` 16.6 GB。

**probe**

方法同前，用 `reach_random_1k` 前 20 回合。4,000 步在本機 MPS 上跑，12,000 步在評估用的 pod 上跑（CUDA）：

| 項目                                 | 4,000 步 | 12,000 步 |
| ------------------------------------ | -------- | --------- |
| 和錄製的 action 的差距（open loop）  | 3.86°    | 0.61°     |
| 換指令，終點移動                     | 2.73°    | 13.48°    |
| 換畫面，終點移動                     | 1.59°    | 14.79°    |
| 換畫面後，離提供畫面的回合錄製的終點 | 12.14°   | 14.10°    |

對照組：這 20 回合錄製的終點兩兩平均相差 16.25°。

- 4,000 步時，輸出幾乎不隨輸入改變：20 回合中有 18 個，換指令或換畫面後終點都移動不到 5°，接近一條平均軌跡。
- 12,000 步時，換指令讓終點移動 13.5°，接近對照組，模型有讀指令。換畫面後，離提供畫面的回合錄製的終點 14.1°，不像只用 `reach_random` 訓練的 SmolVLA 只差 2.1°：模型不是背下「這種擺法對應這個終點」。資料仍是每種擺法只配一個目標，但擺法從 100 種增加到 1,000 種之後，pi0.5 不再背擺法。同一份資料訓練的 SmolVLA 仍然背擺法，見下方「SmolVLA 跑 ReachRandom（1,000 回合）」一節。

**閉環評估**

| 目標牌 | 評估回合 | 成功 | 成功的回合             |
| ------ | -------- | ---- | ---------------------- |
| 紅中   | 14       | 7    | 1、3、7、8、10、43、47 |
| 一萬   | 11       | 2    | 12、14                 |
| 二萬   | 9        | 2    | 4、48                  |
| 青發   | 5        | 2    | 17、24                 |
| 二索   | 4        | 3    | 0、6、39               |
| 三萬   | 4        | 2    | 13、21                 |
| 二筒   | 3        | 1    | 20                     |

- 目標牌同樣以 `ReachEpisode.sample()` 與 `np.random.default_rng(1000 + i)` 重算，在本機的 Newton CPU image 裡執行。
- 每種目標牌都至少成功一次，萬子也是。每種只有 3 到 14 個回合，各自的成功率只能當參考。
- **第一批（第 0 到 24 回合）15/25（60 %），第二批（第 25 到 49 回合）4/25（16 %）**，第 25 到 38 回合連續失敗。ACT 在 ReachSingle 20,000 步也是失敗集中在第二批（13 個裡 10 個）。兩個不同的 policy 都在第二批變差，比較像評估端的問題（例如第二批的 reset），還沒查；如果是，38 % 是低估。
- 前 10 回合的影片長度（幀）：174、56、450、47、44、103、47、54、57、450。成功的是第 0、1、3、4、6、7、8 回合；第 5 回合提早被判失敗，第 2、9 回合逾時。
- rollout 843.6 秒，每回合 16.9 秒。

**失敗的原因**

只有前 10 回合有錄影，以下只能當線索：

- **萬子比較常失敗。** 目標是萬子時 6/24，其他牌 13/26；只看第一批是 5/12 與 10/13。
- **有錄影的 3 個失敗，目標都是萬子：**
  - 第 5 回合要找近端的一萬，停在三萬上方，提早被判失敗。
  - 第 2 回合要找墊子遠端的二萬，往二萬的方向去，最後停在它左側、沒有對準，逾時。
  - 第 9 回合要找遠端的一萬，手臂卻伸向近端，逾時。
- 把這三回合的第 0 幀轉成 policy 收到的影像（`src/data/policy_view.py` 用的同一個 resize）來看：花色與三元牌在任何處理下都分得開，近端萬子的筆畫數也看得出；遠端萬子在不裁切時常常分不出（三萬的三橫糊成一團或像兩橫），裁切後大多數得出但有斷筆，先裁切再用 antialias 的 Lanczos 縮放最清楚。
- 所以三個失敗的原因不同：第 9 回合的目標是遠端的一萬，和遠端萬子不好認的情況吻合；第 2 回合方向對了但沒對準，比較像定位不準；第 5 回合的一萬在近端、一橫很清楚，卻停在三萬，不是解析度造成的，比較可能是指令與牌面的對應出錯。
- 要改善遠端萬子，可以試先裁切再用 antialias 縮放，或讓 policy 靠 `gripper_cam` 近看確認。
- **第二批的問題更大。** 31 個失敗中有 21 個在第二批，萬子與其他牌在第二批都變差（1/12、3/13），所以不只是認牌的問題。重新評估確認是評估流程的問題，見下一節。

##### 重新評估：每批都放在第一批

同一個 checkpoint，在美國的 RTX 6000 Ada 上把兩批各自當成一次 25 回合的評估（`--eval_arg=--seed=1000` 與 `1025`，`--n_episodes 25`），checkpoint 用 `lab.sh eval hf:` 由 pod 直接從 Hub 下載：

| 回合（seed） | 一次跑 50 回合  | 各自跑 25 回合 | 兩次結果相同的回合 |
| ------------ | --------------- | -------------- | ------------------ |
| 1000 到 1024 | 15/25（第一批） | 13/25          | 23/25              |
| 1025 到 1049 | 4/25（第二批）  | 13/25          | 12/25              |
| 合計         | 19/50（38 %）   | 26/50（52 %）  |                    |

- seed 1000 起的回合兩次幾乎一樣（只有第 0、12 回合從成功變失敗），所以結果可以重現；seed 1025 起的回合從 4 個成功變成 13 個。第二批變差是評估流程造成的，不是擺法：前面量過，兩批目標牌的位置與周圍牌的間距都和訓練資料相同。
- **原因：第二批的牌被放回場景的預設位置。** `serve.py` 的 reset 先擺好新的牌、靜置 10 步，靜置之後才用 `begin_reach()` 記下這回合牌的起始位置。靜置期間 `tile_reached()` 拿新擺法的牌去比上一回合的起始位置，判定「牌被推動超過 5 mm」而失敗，Isaac Lab 就在 `step()` 裡自動 reset 環境：手臂設回剛好 0°，牌回到 `scene_reach.usda` 的預設位置，七張排成一直線。所以第二批的 25 回合都在訓練時從沒出現過的直線擺法上評估，指令卻是依抽到的擺法給的。第一次 reset 時還沒有起始位置，不受影響。只有會提早判失敗的 Reach task 受影響；ACT 在 ReachSingle 第二批仍有 24/25，是因為預設位置也只有那一張牌。錄資料的 `scripted.py` 關掉了成功與失敗判定，資料集不受影響。
- 在本機的 Newton CPU image 上重現與驗證：新啟動的 server 第二次 reset 時，靜置的 10 步每一步都以 `failure` 結束，手臂停在 0.000°、`side_cam` 裡的牌排成一直線，同一個 seed 第一次與第三次 reset 的畫面也不同。修正後（`serve.py` 在擺牌前以 `terminations.end_reach()` 清掉上一回合的起始位置，靜置期間若有環境結束就報錯），三次 reset 的手臂軌跡相同，同一個 seed 的畫面逐像素相同。之前一次跑 50 回合的 ReachRandom 評估（包括 SmolVLA 的三次），第二批的數字都不可信。
- 修正後在雲端驗證（美國的 RTX 6000 Ada，PhysX、RTX）：照 [2.3](#23-pi05-的完整流程) 的指令一次跑 50 回合，第一批 14/25、第二批 12/25，共 26/50（52 %）；和兩次各跑一批的結果逐回合比對，兩批各有 24/25 回合相同，各目標牌的成功數也相同。開機 18 分鐘、評估 18 分鐘，約 $0.35。評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261005_071951`。
- 依目標牌：紅中 11/14、一萬 2/11、二萬 2/9、青發 3/5、二索 2/4、三萬 3/4、二筒 3/3。萬子 7/24（29 %），其他牌 19/26（73 %）。排除評估流程的影響後，主要的失敗是一萬與二萬。
- 兩次評估共約 25 分鐘（開機後），rollout 383 與 416 秒；叢集約 25 分鐘，$0.84/小時，約 $0.35。評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261005_060414`（seed 1000）與 `..._055335`（seed 1025）。

**上傳到 Hub**

每個 checkpoint 的 `pretrained_model` 存好後就推到私有 model repo [tc-huang/pi05_mahjong_reach_random_1k](https://huggingface.co/tc-huang/pi05_mahjong_reach_random_1k)，分別在 branch `step-004000`、`step-008000`、`step-012000`；`main` 是 12,000 步。卡片附上牌面圖案的原作者標示。`license` 還沒填：`pi05_base` 包含 PaliGemma，公開前要先確認適用的條款。

**遇到的問題**

- `hf` CLI（huggingface_hub 1.16.1）連 `hf version` 都以 1 結束，最後印出 `click.exceptions.Exit: 0`。第一次 smoke test 在上傳卡片後就因此退出，GPU 閒置約 10 分鐘；`train_pi05.yaml` 改用 Python API 下載與上傳。
- `.env` 裡有給 `lab.sh` 用的 `SKYPILOT_DOCKER_PASSWORD`，`--secret-file .env` 會要求另外兩個 Docker 登入變數，所以改成 `--secret HF_TOKEN`。
- 本機從 Hub 下載 16.6 GB 的 checkpoint 花了約 3.5 小時（第一次在 9.9 GB 時連線中斷），pod 上只要 39 秒。所以 12,000 步的 probe 在評估 pod 上跑；評估前也先讓 pod 從 Hub 下載 checkpoint 到同一個路徑，本機只放小檔案，`lab.sh eval` 推送時就不必上傳權重。
- 評估機：加拿大的 A40 三台都失敗，兩台驅動是 570.195.03，一台 25 分鐘內沒下載完 image；改開美國的 RTX 6000 Ada（`UP_GPUS=RTX6000-Ada:1`）才成功。RTX 3090 也在 `lab.yaml` 的清單裡，但只有 24 GB，放不下 fp32 的 pi0.5（16.6 GB）加上 25 個環境，所以要指定 GPU。

**指令**

```sh
# HF_TOKEN and WANDB_API_KEY in the shell; --secret passes each by name
sky launch -c pi05-reach --secret HF_TOKEN --secret WANDB_API_KEY -i 10 --down \
  skypilot/train_pi05.yaml --env HUB_REPO=tc-huang/pi05_mahjong_reach_random_1k

ACCEPT_EULA=Y UP_GPUS=RTX6000-Ada:1 skypilot/isaaclab/lab.sh up
# First download the checkpoint from the Hub to the same path on the pod.
skypilot/isaaclab/lab.sh eval \
  outputs/lerobot/pi05_20261004_180354/checkpoints/012000/pretrained_model \
  Mahjong-ReachRandom-SO101-v0 --num_envs 25 --n_episodes 50 --viz none \
  --eval_arg=--policy.n_action_steps=10 --eval_arg=--policy.compile_model=false

uv run python src/instruction_probe.py <pretrained_model> \
  --dataset dataset/mahjong_isaac/reach_random_1k --episodes 20 --out <json>
```

模型在 Hub 上，本機的 `outputs/lerobot/pi05_20261004_180354/checkpoints/004000/pretrained_model` 是完整的 4,000 步，`012000/pretrained_model` 只有設定與 processor。評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261005_002509`，probe 結果在 `outputs/probe/pi05_20261004_180354_004000_reach_random_1k.json` 與 `..._012000_reach_random_1k.json`。

耗時與成本，依各機器的每小時單價估算：

| 項目                     | 機器                             | 時間                                                                                                                                                                            | 成本         |
| ------------------------ | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| 訓練叢集（`pi05-reach`） | RTX PRO 6000，加拿大，$2.15/小時 | 共約 5.5 小時：開機與安裝約 5 分鐘；smoke test 與 batch、編譯的比較約 30 分鐘（含卡住的 10 分鐘）；取消的 40,000 步約 11 分鐘；12,000 步訓練約 4.6 小時；結束後閒置 10 分鐘關機 | 約 $11.8     |
| 開機失敗的評估機         | A40 三台，加拿大，$0.49/小時     | 約 13、15、25 分鐘；下載 image 期間是否計費不確定                                                                                                                               | 最多約 $0.43 |
| 評估（`isaaclab`）       | RTX 6000 Ada，美國，$0.84/小時   | 共約 41 分鐘：開機與安裝約 19 分鐘，下載 checkpoint 39 秒，評估約 18 分鐘（rollout 14.1 分鐘），probe 2.6 分鐘                                                                  | 約 $0.57     |
| 下載 checkpoint、probe   | 本機 MacBook Pro                 | 下載約 3.5 小時，4,000 步的 probe 2.5 分鐘                                                                                                                                      | 不另計       |
| 合計                     |                                  |                                                                                                                                                                                 | 約 $12.8     |

##### 失敗型態與 n_action_steps

修正評估之後，把 50 回合拆成 5 次各 10 回合的評估（seed 1000、1010、…、1040 起），讓 `lerobot-eval` 錄下每個回合的 `side_cam` 影片（它只錄每次評估的前 10 回合）。結果同樣是 26/50。24 個失敗依影片長度與最後一幀分類：

| 類型     | 回合數 | 目標是萬子 | 影片裡看到的                                                    |
| -------- | ------ | ---------- | --------------------------------------------------------------- |
| 提早失敗 | 13     | 9          | 43 到 58 幀就結束（2 個較長），手臂很快停在一張不是目標的牌上方 |
| 逾時     | 11     | 7          | 跑滿 450 幀，手臂在墊子遠端附近徘徊，始終沒有停在任何一張牌上   |

- 一半是很快做了錯的決定，一半是做不了決定；兩者都指向「分不清目標是哪一張」，萬子佔了 16 個。
- 和目標牌的位置無關：成功、提早失敗、逾時三組的目標位置平均值與周圍牌的間距（51 到 53 mm）都相近。
- 影片只有 `side_cam`，手臂停在哪張牌上方，有些回合只能大致判斷。

同一次開機另外用 `--eval_arg=--policy.n_action_steps=5` 跑 50 回合：23/50（46 %），47 回合的結果和 `n_action_steps=10` 相同，沒有任何一回合因此變成成功。更頻繁地重新規劃救不回失敗，問題在選牌，不在動作的精度，所以維持 10。

兩項共開機約 50 分鐘（美國的 RTX 6000 Ada，$0.84/小時），約 $0.7。評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261005_080242` 到 `..._082317`（每次 10 回合）與 `..._082838`（`n_action_steps=5`）。

#### 2026-10-05：pi0.5 解凍視覺編碼器，從 12,000 步接著練

想知道凍結的 SigLIP 是不是分不出萬子的原因，所以從上一節的 12,000 步接著練，只把視覺編碼器解凍，資料不變。預算約 $5，所以只練了 3,500 步。

| 設定        | 值                                                                                                                |
| ----------- | ----------------------------------------------------------------------------------------------------------------- |
| 起點        | `tc-huang/pi05_mahjong_reach_random_1k` 的 `step-012000`（`BASE_REPO`、`BASE_REVISION`）                          |
| 解凍        | `--policy.freeze_vision_encoder=false`，可訓練參數 41.4 億（凍結時 37.3 億）                                      |
| 步數、batch | 3,500 步、batch 16，約 0.7 個 epoch；lr 峰值 2.5e-5、warmup 200 步、cosine 在 3,500 步衰減；每 1,750 步存一次     |
| 機器        | RunPod 捷克的 RTX PRO 6000（96 GB）                                                                               |
| 模型        | 私有 repo `tc-huang/pi05_mahjong_reach_random_1k_vision`，branch `step-001750`、`step-003500`，`main` 是 3,500 步 |

- 速度與記憶體：穩定後每步 1.40 秒（凍結時 1.34 秒），PyTorch 峰值 75.4 GB，nvidia-smi 92.3 GB，batch 16 仍放得下。
- loss：從 12,000 步接著練，第 200 步 0.043，學習率升到峰值時到 0.083，之後降到第 3,000 步的 0.029；凍結時練到 12,000 步是 0.022。

評估方式同前（Isaac Lab、PhysX、RTX，headless，`--num_envs 25`、50 回合、seed 從 1000 起，修正後的 `serve.py`）：

| 目標牌 | 凍結（12,000 步） | 解凍再練 3,500 步 |
| ------ | ----------------- | ----------------- |
| 紅中   | 11/14             | 11/14             |
| 一萬   | 2/11              | 1/11              |
| 二萬   | 2/9               | 1/9               |
| 青發   | 3/5               | 4/5               |
| 二索   | 2/4               | 2/4               |
| 三萬   | 3/4               | 1/4               |
| 二筒   | 3/3               | 3/3               |
| 合計   | 26/50（52 %）     | 23/50（46 %）     |

- 39 回合的結果相同；4 回合變成成功，7 回合變成失敗。整體差 3 回合，在評估本身的波動範圍內；萬子從 7/24 降到 3/24，沒有改善。
- 只練了不到 1 個 epoch，loss 也還沒降回凍結時的水準，所以只能說「這麼少的訓練量解凍視覺沒有幫助」，不能斷定解凍沒有用。另一個可能是瓶頸在 224 × 224 的解析度：遠端萬子的筆畫在輸入裡已經斷掉，編碼器解不解凍都分不出來。原本想用 512 × 512 輸入的 SmolVLA 在同一份資料上的結果分辨這兩種情況，但它不讀指令，分辨不了，見下一節。
- 第一次啟動時，資料集從本機經 `file_mounts` 上傳到捷克的 pod，12 分鐘只傳了 136 MB。取消後讓 pod 從 Hub 下載同一份資料集只要 16 秒，再對同一個叢集重新啟動。之後 `train_pi05.yaml` 改成由 pod 從 Hub 下載資料集，`skypilot/launch.sh` 也會擋下超過 200 MB 的上傳。

耗時與成本，依各機器的每小時單價估算：

| 項目                      | 機器                           | 時間                                                                                                 | 成本        |
| ------------------------- | ------------------------------ | ---------------------------------------------------------------------------------------------------- | ----------- |
| 訓練叢集（`pi05-vision`） | RTX PRO 6000，捷克，$2.15/小時 | 共約 1.7 小時：上傳資料集與重新啟動約 15 分鐘，安裝與下載 checkpoint 約 3 分鐘，編譯與訓練約 85 分鐘 | 約 $3.7     |
| 評估（`isaaclab`）        | RTX 6000 Ada，美國，$0.84/小時 | 開機約 19 分鐘（含找空機），評估約 18 分鐘                                                           | 最多約 $0.5 |
| 合計                      |                                |                                                                                                      | 約 $4.2     |

評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261005_110254`。

```sh
skypilot/launch.sh -c pi05-vision -i 5 --down skypilot/train_pi05.yaml \
  --env BASE_REPO=tc-huang/pi05_mahjong_reach_random_1k --env BASE_REVISION=step-012000 \
  --env HUB_REPO=tc-huang/pi05_mahjong_reach_random_1k_vision \
  --env TRAIN_ARGS="--policy.freeze_vision_encoder=false --steps=3500 --save_freq=1750 \
--policy.scheduler_warmup_steps=200 --policy.scheduler_decay_steps=3500"
```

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

#### 2026-10-05：SmolVLA 跑 ReachRandom（1,000 回合）

想知道 pi0.5 分不出萬子，是不是 224 × 224 的解析度造成的。SmolVLA 的輸入是 512 × 512，用同一份資料訓練，如果它的萬子明顯比較好，就指向解析度。訓練在本機跑，不花錢。

| 設定        | 值                                                                                                                                |
| ----------- | --------------------------------------------------------------------------------------------------------------------------------- |
| 起點        | `lerobot/smolvla_base`                                                                                                            |
| 資料        | `dataset/mahjong_isaac/reach_random_1k`，和 pi0.5 相同；`side_cam` 不裁切，由 SmolVLA 縮放並補邊到 512 × 512，`--rename_map` 同前 |
| 凍結        | LeRobot 預設：凍結 VLM，只訓練 action expert；可訓練參數 1.00 億，總共 4.50 億                                                    |
| 步數、batch | 10,000 步、batch 64，共 64 萬個樣本，約 8.2 個 epoch；lr 1e-4，chunk 50；沒有 compile；每 2,500 步存一次                          |
| 機器        | 本機 MacBook Pro（M5 Max，MPS）                                                                                                   |
| 模型        | 私有 repo `tc-huang/smolvla_mahjong_reach_random_1k`，branch `step-002500` 到 `step-010000`，`main` 是 10,000 步                  |

- 速度：平均每步 3.72 秒（每秒 17 個樣本），共 10 小時 20 分。W&B run `team-tc-huang/lerobot/kh2eb4os`。
- loss：第 200 步 0.468、4,000 步 0.115、8,000 步 0.028、10,000 步 0.025。
- 上傳：每個 checkpoint 的 `model.safetensors` 907 MB，Hub 只傳和已上傳內容不同的部分，每個約 134 MB；本機上傳約 0.3 到 0.9 MB/秒，4 個 checkpoint 共約 29 分鐘。

**probe：同一份資料，SmolVLA 仍然背擺法**

方法同前，`reach_random_1k` 前 20 回合，10,000 步，本機 MPS：

| 項目                                 | SmolVLA，`reach_random`，20,000 步 | SmolVLA，`reach_random_1k`，10,000 步 | pi0.5，`reach_random_1k`，12,000 步 |
| ------------------------------------ | ---------------------------------- | ------------------------------------- | ----------------------------------- |
| 和錄製的 action 的差距（open loop）  | 0.25°                              | 0.93°                                 | 0.61°                               |
| 換指令，終點移動                     | 2.38°                              | 5.42°                                 | 13.48°                              |
| 換畫面，終點移動                     | 13.78°                             | 14.01°                                | 14.79°                              |
| 換畫面後，離提供畫面的回合錄製的終點 | 2.06°                              | 5.63°                                 | 14.10°                              |
| 對照：錄製的終點兩兩相差             | 15.1°                              | 16.25°                                | 16.25°                              |

- 換指令，終點只移動 5.4°，約是對照組的三分之一，pi0.5 是 13.5°。
- 換畫面後，離提供畫面的回合錄製的終點只差 5.6°：多半照擺法，去那個擺法在訓練資料裡的目標牌，不是指令說的那張。比只用 100 回合時（2.1°）鬆一些，但仍以背擺法為主。
- 所以「擺法增加到 1,000 種，背擺法就不再是捷徑」只對 pi0.5 成立。兩者最明顯的差別是 SmolVLA 凍結 VLM、只訓練 action expert，指令與牌面的對應只能靠預訓練的 VLM，pi0.5 則有訓練 Gemma 語言模型。練多久應該不是主因：100 回合時 5,000 步與 20,000 步對指令的反應相同。這次沒有拆開驗證。

**閉環評估：沒有做**

- 原本要看萬子的成功率，但模型不讀指令，萬子成功或失敗都反映不出解析度，回答不了這節的問題。
- 評估的擺法都沒在訓練裡出現過，背下的擺法派不上用場，預期接近只用 100 回合時的 4 % 到 8 %。結果不會改變 pi0.5 的下一步，所以取消。
- pi0.5 的萬子是不是解析度問題，仍然沒有答案。要回答，得直接改 pi0.5 的輸入重練，例如只裁出牌所在的區域，或先裁切再用 antialias 的 Lanczos 縮放。

取消前已經在開評估機：RTX 6000 Ada 各區幾乎都沒有空機，新加坡開到的一台驅動是 570.x，約 16 分鐘後才在安裝時檢查出來並換機，之後兩次各區都沒有空機，`lab.sh up` 試滿 3 次放棄。改用 `lab.yaml` 預設的 `any_of`（不設 `UP_GPUS`）後，很快在日本開到 A40，在安裝途中關機。

模型在 `outputs/lerobot/smolvla_20261005_053447/checkpoints/<步數>/pretrained_model`（2,500 到 10,000 步）與 Hub；probe 結果在 `outputs/probe/smolvla_20261005_053447_010000_reach_random_1k.json`。

耗時與成本：

| 項目                   | 機器                                        | 時間                  | 成本         |
| ---------------------- | ------------------------------------------- | --------------------- | ------------ |
| 訓練與上傳 Hub         | 本機 MacBook Pro（MPS）                     | 約 10 小時 50 分      | 不另計       |
| probe                  | 本機 MacBook Pro（MPS）                     | 幾分鐘                | 不另計       |
| 開機失敗與取消的評估機 | RTX 6000 Ada，新加坡，$0.84/小時；A40，日本 | 約 16 分鐘、約 2 分鐘 | 最多約 $0.24 |
| 合計                   |                                             |                       | 最多約 $0.24 |

```sh
DATASET_ROOT=dataset/mahjong_isaac/reach_random_1k \
  scripts/train_lerobot.sh smolvla --steps=10000 --save_freq=2500 \
  --policy.device=mps --num_workers=8 --wandb.enable=true --wandb.disable_artifact=true
uv run python src/instruction_probe.py \
  outputs/lerobot/<run>/checkpoints/010000/pretrained_model \
  --dataset dataset/mahjong_isaac/reach_random_1k --episodes 20 \
  --rename_map '{"observation.images.side_cam": "observation.images.camera1", "observation.images.gripper_cam": "observation.images.camera2"}' \
  --out outputs/probe/<run>_010000_reach_random_1k.json
```

## 4. 實機

模擬和資料集用的是 SO-101，實體手臂是 SO-100（12 V、保留減速齒輪），兩者的落差還沒量過。實體設備見[機器人與設備](../../README_zh_hant.md#機器人與設備)。

### 4.1 關節校正

讓實體手臂經 LeRobot 讀出的關節角度，和模擬手臂、資料集的角度一致，`hold_pose.py` 和之後的實機評估才能直接用資料集的數值。2026-10-10 在實體 SO-100 上用零點治具做過，結果見下面的[校正結果](#校正結果2026-10-10)。

LeRobot 0.6.1 開啟 `use_degrees` 時，0 度是校正範圍的中點。模擬手臂的零點在每個手臂關節 limit 的中間。所以 `so_follower_home.py` 取代 `lerobot-calibrate`：手臂撐在模擬的零點姿勢時，設定 homing offset 讓這個姿勢讀成 2047，再把範圍寫成以 2047 為中心、和模擬一樣寬，兩邊的 0 度就是同一個姿勢。

- **舊的校正不能用。** `my_so100_follower.json` 裡，`shoulder_lift` 和 `elbow_flex` 的範圍是 0 到 4094、0 到 4095，多半是校正時擺的姿勢離中點太遠，掃範圍時編碼器繞過了 0 和 4095，讀值在那裡會跳 360°。2026-10-10 已重新校正成 `so100_sim`，舊檔留著沒刪，但馬達裡的校正已經換成 `so100_sim` 的。
- **方向只能檢查，不能修正。** degree 模式會忽略 calibration 的 `drive_mode`。腳本會請你把每個關節往模擬的正方向轉，讀值變小的手臂關節會在最後列出來，要另外在程式裡換算。夾爪是 0 到 100 模式，`drive_mode` 有作用，腳本依張開時讀值變大或變小自己設定。
- **夾爪以閉合為準。** 模擬夾爪的下限 -10° 時，兩片夾爪尖端相距約 2 mm，所以歸零時讓實體夾爪閉合，再從那裡往張開的方向取模擬的 110°。資料集的 0 到 100 和實機就是同樣的開口角度。
- **限位只用來檢查。** 範圍取自模擬，不取自實機；但範圍同時是馬達的位置上限，實機若在到達 limit 前就被擋住，馬達會頂著限位或接線出力。所以第一次校正時要把每個關節推到兩端，實機限位比模擬窄的關節，寫入的範圍以實機為準，並印出 `note:`。同一支手臂之後重新校正，可以加 `--skip-stops` 跳過。

**相關檔案**

- `scripts/real/so_follower_zero_pose.py`：從模擬手臂的 USD 印出零點姿勢、各關節的正方向與範圍。
- `scripts/real/so_follower_home.py`：取代 `lerobot-calibrate`，歸零、檢查方向與限位，把校正寫進馬達並存成 LeRobot 的校正檔。`--leader` 改校正 leader。不會覆蓋已存在的 `--id`。
- `scripts/real/so_follower_read.py`：關閉扭力後持續印出各關節的角度，不送任何目標，手臂只會被手移動；也比對馬達裡的校正和校正檔是否一致。
- 兩個腳本都依 PEP 723 標頭用 `uv run` 執行。
- `~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json`：LeRobot 的校正檔；leader 的在 `teleoperators/so_leader/`。

**指令**

1. 印出要擺的零點姿勢，以及每個關節正方向的轉法：

   ```sh
   uv run scripts/real/so_follower_zero_pose.py
   ```

   零點姿勢是上臂往前傾約 14°、前臂和手腕朝正前方水平，夾爪轉軸接近水平、活動夾爪在上。沒有[零點治具](../../assets/robots/so_follower/README_zh_hant.md#零點治具)時，用伺服馬達 horn 的中心當關節軸的位置，拿尺量兩個軸心的前後與高度差：

   | 關節            | 零點姿勢                                                            |
   | --------------- | ------------------------------------------------------------------- |
   | `shoulder_pan`  | 手臂朝正前方，和底座的左右對稱線平行；手臂本身在對稱線右側 18.3 mm  |
   | `shoulder_lift` | `elbow_flex` 軸心在 `shoulder_lift` 軸心前方 28.0 mm、上方 112.6 mm |
   | `elbow_flex`    | `wrist_flex` 軸心在 `elbow_flex` 軸心前方 134.9 mm、上方 5.2 mm     |
   | `wrist_flex`    | `wrist_roll` 的轉軸水平，和 `wrist_flex` 軸心同高                   |
   | `wrist_roll`    | 夾爪轉軸左右向，左端高 2.8°；活動夾爪在固定夾爪上方                 |
   | `gripper`       | 閉合                                                                |

2. 校正 follower，取一個新的 `id`。腳本依序提示：
   1. 扭力關閉後，用零點治具把手臂撐在零點姿勢、夾爪閉合，按 Enter 歸零；沒有治具時就扶住手臂維持上面的零點姿勢。
   2. 抬起手臂、拿走治具，按 Enter；接著依提示把每個關節往正方向轉 10° 以上，讀到了就會換下一個。
   3. 把每個關節推到兩端的機構限位，按 Enter。

   ```sh
   uv run scripts/real/so_follower_home.py --port <port> --id so100_sim
   ```

3. 看輸出：出現 `note:` 時照它把 `build_so_follower.py` 的 `JOINT_LIMITS_DEG` 改成同樣的值並重建；最後列出 `reversed:` 時，那些關節的轉向和模擬相反，腳本以 1 結束，校正檔仍會寫出。
4. 之後連手臂都用 `--robot.id=so100_sim`（`hold_pose.py` 是 `--id so100_sim`）。
5. 只讀檢查：把手臂放回治具，每個關節應讀到約 0°、夾爪約 0；再扶著手臂把各關節往正方向轉，讀數要變大。

   ```sh
   uv run scripts/real/so_follower_read.py --port <port> --id so100_sim
   ```

6. 用 [4.2 相機對照](#42-相機對照)驗證：讓手臂停在資料集的幾幀，看實機手臂和模擬手臂疊不疊得上。

leader 也要用同一個腳本加 `--leader` 校正，遙控錄下的實機資料才會和模擬的角度一致。零點治具是照 follower 的固定夾爪設計的，leader 末端是握把，治具和握把的零點都還沒驗證過。

#### 校正結果（2026-10-10）

實體 SO-100 follower，手臂撐在零點治具上歸零，`--id so100_sim`。`so_follower_home.py` 的輸出（角度，夾爪是閉合起算的開口角度）：

| 關節            | 推到兩端的讀數  | 寫入的範圍      | 和模擬比                                    |
| --------------- | --------------- | --------------- | ------------------------------------------- |
| `shoulder_pan`  | -104.8 到 102.8 | -100.0 到 100.0 | 同模擬                                      |
| `shoulder_lift` | -96.6 到 98.9   | -96.6 到 96.6   | 比模擬的 ±100 窄，`note:`                   |
| `elbow_flex`    | -101.6 到 90.5  | -90.0 到 90.0   | 同模擬；上限離機構限位只有 0.5°             |
| `wrist_flex`    | -109.6 到 103.5 | -95.0 到 95.0   | 同模擬                                      |
| `wrist_roll`    | -179.3 到 146.9 | -146.9 到 146.9 | 比模擬的 ±150 窄，`note:`；146.9 是線材拉緊 |
| `gripper`       | 0.2 到 123.7    | 0.0 到 110.0    | 同模擬                                      |

- 沒有 `reversed:`，夾爪也不是 `drive_mode 1`：六個關節的讀值都和模擬同向。
- 兩個 `note:` 還沒照步驟 3 改 `JOINT_LIMITS_DEG`。改了會換掉之後所有模擬、錄製和訓練用的手臂，而現有的 v1 資料集與 [解凍 SigLIP 的 checkpoint](v1_pi05_reach07_v0faces_zh_hant.md) 都碰不到新的限位：訓練資料的 `shoulder_lift` 最低 -90°（起始姿勢），`wrist_roll` 在 -67 到 0°，閉環評估最遠到 -116°。
- `elbow_flex` 的起始姿勢是 +90°，正好是寫入範圍的上限，機構限位在 90.5°。歸零若差超過 0.5°，命令回到起始姿勢時肘部會頂著限位出力，第一次讓手臂動時要注意。
- `wrist_roll` 往負方向轉到 -179.3°，原始讀值 8，再 8 格就會繞過 0；重新校正時這一側不用轉這麼多。

寫進馬達與 `~/.cache/huggingface/lerobot/calibration/robots/so_follower/so100_sim.json` 的值（原始讀值）：

| 關節            | ID  | homing offset | range_min | range_max |
| --------------- | --- | ------------- | --------- | --------- |
| `shoulder_pan`  | 1   | -7            | 909       | 3185      |
| `shoulder_lift` | 2   | 1041          | 948       | 3146      |
| `elbow_flex`    | 3   | -1001         | 1023      | 3071      |
| `wrist_flex`    | 4   | 10            | 966       | 3128      |
| `wrist_roll`    | 5   | 46            | 376       | 3718      |
| `gripper`       | 6   | 1246          | 2047      | 3298      |

步驟 5 的只讀檢查（`so_follower_read.py`，扭力關閉）：

- 馬達裡的校正和校正檔相同。
- 手臂放回治具上：`shoulder_pan` -0.35 到 -0.44°、`shoulder_lift` -0.18°、`elbow_flex` -0.18°、`wrist_flex` 0.44°、`wrist_roll` 0.44°、夾爪 0.96，都在 0.5° 內（夾爪 0.96 約 1°）。
- 依序把每個關節往正方向轉：`shoulder_pan` 15 到 37°、`shoulder_lift` -1 到 46°、`elbow_flex` 約 -33 到 18°、`wrist_flex` 約 -7 到 54°、`wrist_roll` 0 到 45°、夾爪 0 到 40，都變大。轉 `shoulder_lift` 時扶著前臂，`elbow_flex` 和 `wrist_flex` 先往負的方向變，是相對角度改變，不是方向錯。

還沒做：步驟 6 讓手臂出力停到資料集的幾幀（`hold_pose.py`），這一步手臂會動。

### 4.2 相機對照

把實體的 `side_cam`（v0）、`front_cam`（v1）、`gripper_cam` 和模擬為它們渲染的畫面拿來對照，確認相機的位置和鏡頭跟資料集一致。只做比對，不會修改相機或場景。完整步驟、按鍵和驗證方式見 [src/env/lightbox 的「對照實機相機」](../../src/env/lightbox/README_zh_hant.md#對照實機相機)。

**相關檔案**

- `scripts/real/calibrate_camera.py`：在 640 × 480 下校正 webcam 的內參，依 OpenCV 的 Python 校正教學。依 PEP 723 標頭用 `uv run` 執行。
- `scripts/real/compare_camera.py`：把 webcam 即時畫面透過場景的鏡頭重新映射，疊在資料集同一台相機的畫面上。依 PEP 723 標頭用 `uv run` 執行。
- `scripts/real/locate_front_cam.py`：用平放在墊子上的 A4 棋盤，以 `solvePnP` 算出實機 `front_cam` 的位置與朝向，印出要怎麼移動、轉動才會和模擬一致，並在畫面上畫出角點與墊子應在的位置。依 PEP 723 標頭用 `uv run` 執行。
- `scripts/real/touch_pad.py`：扭力關閉，用手把固定側夾爪的尖點碰到棋盤上的 5 個角點，從關節角度算出尖點位置，和角點比對，再算出手臂相對於墊子轉了多少、偏了多少。依 PEP 723 標頭用 `uv run` 執行。
- `scripts/real/hold_pose.py`：讓實體 follower 停在資料集某一幀的關節狀態，補上伺服馬達的下垂，最後放回原位。依 PEP 723 標頭用 `uv run` 執行。還沒在實體手臂上跑過。

**指令**

1. 內參，每台相機做一次。照[相機內參校正](#相機內參校正)的規格用 calib.io 產生棋盤格，以 100 % 比例列印並量一格的邊長，先設定好對焦再校正：

   ```sh
   uv run scripts/real/calibrate_camera.py outputs/camera_calib/side_cam \
     --camera 0 --square-mm 20.0
   ```

2. `side_cam`：把場景擺成和參考幀相同，移動實體 C920 直到墊子、牌架和牆面對齊。牌的位置每回合都隨機，以固定不動的物件對齊：

   ```sh
   uv run scripts/real/compare_camera.py --camera 0 --key side_cam \
     --intrinsics outputs/camera_calib/side_cam/intrinsics.json \
     --dataset dataset/mahjong_isaac/tray_round --episode 0 --frame 0
   ```

3. `gripper_cam`：選一幀夾爪往下看墊子的畫面，在一個終端機讓手臂停在該幀，在另一個終端機比對：

   ```sh
   uv run scripts/real/hold_pose.py \
     --port <port> --id <robot id> \
     --dataset dataset/mahjong_isaac/tray_round --episode 0 --frame <frame>
   uv run scripts/real/compare_camera.py --camera 1 --key gripper_cam \
     --intrinsics outputs/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
     --dataset dataset/mahjong_isaac/tray_round --episode 0 --frame <frame>
   ```

4. v1 的 `front_cam`：照 `assets/scenes/mahjong/layout.json` 的 `cameras.front_cam.placement_in_box` 擺好 C920 和支架，泡棉墊照 `pad` 擺，再和 v1 資料集的第 0 幀比對；手臂在休息姿勢，畫面上方只露出夾爪。鏡頭讀自 `assets/scenes/mahjong/env.usda`。墊子靠鏡頭的兩個角離畫面左右邊只有約 5 px，擺歪就會被切掉。`gripper_cam` 照步驟 3 比對，資料集換成 v1 的；v1 的 `gripper_cam` 和 v0 是同一顆鏡頭。

   ```sh
   uv run scripts/real/compare_camera.py --camera 0 --key front_cam \
     --intrinsics outputs/camera_calib/front_cam/intrinsics.json \
     --dataset dataset/mahjong_v1/reach07_v0 --episode 0 --frame 0
   ```

5. v1 的 `front_cam` 用棋盤量化：把[相機內參校正](#相機內參校正)的 A4 棋盤平放在墊子上，四邊對齊墊子，長邊橫過畫面。印表機沒有以 100 % 列印時，格子和白邊不是 PDF 的 20 mm、左右 38.5 mm、上下 25 mm，量實際印出的四邊白邊（從紙邊量到棋盤最外側黑格的邊，左右上下以相機畫面為準，上是靠手臂那邊）傳給 `--margins-mm`，格寬和棋盤位置由它算出。棋盤貼在板子上時，用 `--thickness-mm` 填紙面比墊子高多少。v1 的 `front_cam` 和 v0 的 `side_cam` 是同一台 C920，內參沿用 `side_cam` 的。

   ```sh
   uv run scripts/real/locate_front_cam.py --camera 0 \
     --intrinsics outputs/camera_calib/side_cam/intrinsics.json \
     --margins-mm <左> <右> <上> <下>
   ```

   畫面上綠圈是模擬相機裡角點的位置、綠框是墊子，紅色十字是找到的角點；文字列出角點差幾 px、相機要往哪裡移幾 mm、俯角與水平轉向差幾度。移動相機直到紅色十字落在綠圈上、移動量接近 0。`s` 存下畫面和數字。2026-10-10 用合成畫面驗證：相機偏 8 mm、低 5 mm、俯角多 1.5°、轉 1° 時，算出的移動與角度和真值差 0.2 mm、0.04° 以內。

#### `front_cam` 擺放結果（2026-10-10）

實體 C920（OpenCV index 0）照第 5 步調整，內參沿用 `side_cam` 的（RMS 0.27 px）。這張棋盤印成約 96.3 %，量到的白邊是左 45、右 40、上 28、下 28 mm（以相機畫面為準），所以 `--margins-mm 45 40 28 28`，格寬算成 19.27 × 19.25 mm。

| 項目                                  | 第一次量            | 最後                | 模擬   |
| ------------------------------------- | ------------------- | ------------------- | ------ |
| 角點和模擬的平均差                    | 0.9 px              | 1.1 到 1.2 px       | 0      |
| 俯角                                  | 62.18°              | 62.35°              | 62.99° |
| 水平轉向                              | 往左偏 1.44°        | 往左偏 0.93°        | 0°     |
| 滾轉                                  | +0.54°              | +0.46°              | 0°     |
| 要移到模擬的量（燈箱座標 dx、dy、dz） | −3.4、−3.8、+4.2 mm | −3.0、−2.6、+3.8 mm | 0      |

- 最後連拍三張，彼此差 0.1 mm、0.01° 以內；擬合誤差 0.17 到 0.18 px。
- 停在這裡的理由：policy 看到的墊子平面和模擬只差約 1 px。剩下的角度誤差大多被幾 mm 的位置誤差抵消，只會讓高出墊子的牌（17 mm）與手臂有很小的視差。
- 中途有一次紙轉了 180° 放，calib.io 的小字在畫面上方、上下顛倒；那時左右白邊對調，算出的位置在左右方向會差 5 mm。最後的畫面小字在左下、是正的，和 `45 40` 一致。
- 程式只量相機相對於棋盤的位置；棋盤相對於 `shoulder_pan` 轉軸的位置（靠手臂的邊在轉軸前方 12.5 cm、左右置中）沒有用程式驗證。
- 存檔：`outputs/locate_front_cam/20261010-160617_*.png`、`20261010-160621_*.png`（不進版控）。

#### `gripper_cam` 比對結果（2026-10-10）

腕部 webcam（macOS 裝置名稱 `GENERAL WEBCAM`，這次是 OpenCV index 1）照第 3 步，以 `--rotate-180` 和它自己的內參（RMS 0.24 px）與 v1 資料集第 0 幀比對。手臂扭力關閉、沒有用 `hold_pose`：腕部相機固定在夾爪上，畫面裡的夾爪只隨開口改變，和手臂的姿勢無關，所以只把夾爪尖端撥開約 1.6 cm（第 0 幀的開口 9.1）。

- 換算到模擬鏡頭後，兩片夾爪的位置與間距和模擬差約 10 px（約 0.7°）以內；夾爪離鏡頭太近而失焦，邊緣只能抓個大概。視角 41.2 × 31.4°，模擬 41.3 × 31.5°。2026-10-03 擬合的支架角度不用改。
- 沒有換算的原始畫面（只轉正）裡，夾爪比模擬偏左約 50 px、偏下約 35 px：轉正後的主點在 (266, 266)，不在畫面中央 (320, 240)，再加上畸變（k1 0.14）。模擬的相機是沒有畸變、主點在中央的針孔，所以實機跑 policy 時，畫面要先換算到模擬的鏡頭。`front_cam` 的主點 (329, 245) 只偏約 9、5 px，但同樣有畸變（k1 0.13）。
- 存檔：`outputs/compare_camera/20261010-161515_gripper_cam_*.png`、`20261010-161520_gripper_cam_*.png`（不進版控）。

#### 手臂與墊子的位置（碰點，2026-10-10）

`front_cam` 只能確定相機相對於墊子的位置，手臂相對於墊子要另外量。棋盤照第 5 步鋪在墊子上，扭力關閉，用手把固定側夾爪的尖點（成功判定用的那一點）依序碰到 5 個內角點：靠手臂一排的兩端、遠端一排的兩端與中間，離 `shoulder_pan` 轉軸 19 到 30 cm。每點讀 0.5 s 的關節角度取平均，用模擬手臂的運動學算出尖點位置，手臂照 `layout.json` 擺放。運動學從零點姿勢開始，由腕部往底座依序繞各關節的轉軸旋轉，轉軸與正方向沿用 `so_follower_zero_pose.py`；算出的 `shoulder_pan` 轉軸在 (−0.2138, 0) m，和 `layout.json` 相同，資料集 4 幀的尖點投影到模擬的 `front_cam` 畫面都落在固定側夾爪的尖端。擬合手臂偏移的部分，用已知的旋轉 1.5°、平移 (4, −3) mm 加 0.5 mm 雜訊驗證，算回 1.59°、(3.9, −3.3) mm。

```sh
uv run scripts/real/touch_pad.py --port <port> --id so100_sim \
  --margins-mm <左> <右> <上> <下> --thickness-mm <紙面比底座所站平面高幾 mm，減 2>
```

結果（`--margins-mm 45 40 28 28 --thickness-mm 0`，紙面比底座所站平面高 2 mm，和模擬相同）：

| 項目                     | 量到的                      | 對 policy 的影響                                    |
| ------------------------ | --------------------------- | --------------------------------------------------- |
| 繞 `shoulder_pan` 轉軸轉 | 從上方看逆時針 2.45°        | 尖點在墊子上側向偏 8 到 13 mm（離轉軸 19 到 30 cm） |
| 平移                     | 往手臂的右邊 3.5 mm，前後 0 | 各處偏 3.5 mm                                       |
| 紙面高度                 | 比運動學預期高 3.5 mm       | 懸停會低約 3.5 mm，原本在牌面上方 2 到 8 mm         |
| 擬合後的殘差             | 1.2 到 2.6 mm               | 在碰點與關節校正（0.5° 在 30 cm 約 2.6 mm）的範圍內 |

- 「轉了 2.45°」等於 `shoulder_pan` 為 0° 時手臂往它自己的左邊偏。這和 `shoulder_pan` 的零點偏了 2.45° 對尖點的效果相同，分不出來；不論是哪一個，修正方式都是繞轉軸把底座從上方看順時針轉 2.45°，再往手臂的左邊移 3.5 mm。
- 高度差沒有逐點檢查：只記下了擬合的摘要，沒有每點的 dz，所以分不出是整個平面高了（SO-100 與 SO-101 底座不同、墊高不是剛好 2 mm），還是 `shoulder_lift`、`elbow_flex` 的校正偏了。
- 擁有者決定第一次實機測試先不修正。成功率若明顯低於模擬，先修這兩項。
- 之前另有一次只碰了 2 點就中止，當時紙沒有墊高，不採用。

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

pi0.5 在本機 MacBook Pro（MPS）上用兩個視角推一個 chunk，bf16 約 189 ms、fp32 約 376 ms；見 [v1_pi05_mac_inference_zh_hant.md](v1_pi05_mac_inference_zh_hant.md)。2026-10-10 第一次實機測試（二筒）的經過、問題的診斷方式與修法見 [v1_pi05_real_first_test_zh_hant.md](v1_pi05_real_first_test_zh_hant.md)：實機改用同步推論，並以 `--sim-start` 讓每回合從模擬的起始姿勢開始後，3 回合都先去了二筒，剩下的失敗是撞牌。針對那次的問題 4、問題 5，錄了每回合起始姿勢偏移、懸停時推開再帶回的 twos 資料集（[錄製紀錄](v1_reach07_twos_dart_record_zh_hant.md)），並從 `pi05_base` 訓練 20,000 步（[訓練與評估紀錄](v1_pi05_reach07_twos_dart_zh_hant.md)）：模擬裡起始偏移 5° 時成功 52/84，停住之後沒有漂走，失敗都是認錯牌面。

模擬的相機是沒有畸變、主點在中央的針孔，實機 webcam 兩者都有，同一個場景在畫面上的位置不同（腕部相機的夾爪差約 50 px，見[`gripper_cam` 比對結果](#gripper_cam-比對結果2026-10-10)）。所以實機跑 policy 要用 `scripts/real/rollout_sim_lens.py`：它照原樣執行 `lerobot-rollout`、接受它所有的參數，只在 robot 的 observation 交給 policy 與錄進資料集之前，用各相機的內參把畫面換算到模擬的鏡頭，和 `compare_camera.py` 的換算相同（2026-10-10 用存下的腕部相機畫面比對，逐像素相同）。`--lens NAME=INTRINSICS` 的 `NAME` 是 `--robot.cameras` 裡的 key；相機設定了 `rotation: 180` 的，後面加 `,rotate180`。少了任一台相機的 `--lens`，或多了沒有畫面的 `--lens`，都會停下來。

```sh
uv run scripts/real/rollout_sim_lens.py \
  --lens front_cam=outputs/camera_calib/side_cam/intrinsics.json \
  --lens gripper_cam=outputs/camera_calib/gripper_cam/intrinsics.json,rotate180 \
  --inference.type=sync --policy.n_action_steps=10 --sim-start \
  <lerobot-rollout 的其他參數>
```

`--sim-start` 讓每回合都從模擬的起始姿勢開始（`SO101_REST_DEG`）。2026-10-10 的離線診斷發現，這個 checkpoint 只有在第 0 幀的 state 落在起始姿勢的 token 上時，才會看畫面、讀指令：pi0.5 把 state 依訓練資料的 q01、q99 正規化後切成 256 格寫進 prompt，而模擬的每一回合都從完全相同的姿勢開始。實機第 0 幀差幾度時，7 句指令的預測終點都擠在同一處（相差約 5 mm，和只換 noise seed 相同），模擬是約 60 mm；把 state 換成精確的起始姿勢，同樣的實機畫面上二筒的終點 7 次有 6 次落在二筒上，紅中、青發、二索也大多落在對的牌上。所以第一回合之前、以及取代上面的回起點，手臂都被帶到起始姿勢，依讀到的誤差逐步修正目標，直到每個關節的讀值都和起始姿勢產生相同的 token（`shoulder_pan` 這一格只有 0.065° 寬，比編碼器的一格還窄）；每回合第一幀的讀值若都在起始姿勢 `--snap-within`（0.5°）以內，送給 policy 與錄進資料集的就是起始姿勢本身。長期的做法是訓練時讓起始姿勢隨機偏移，或對 state 加雜訊。

它另外換掉 rollout 讓手臂回到起始姿勢的做法。LeRobot 在回合之間用固定的 1 s 拉回起點，但 `--robot.max_relative_target` 把每個目標限制在目前位置附近，1 s 結束時手臂可能還差幾十度，下一回合就從別的姿勢開始；換成以每秒 30° 移動，再持續送起點，直到每個關節都在 2° 內（最多 6 s）。用會被限速的假手臂測：LeRobot 的做法 1 s 後 `shoulder_lift` 還差 68°，新的 5 s 後差 0.6°。

推論用 `--inference.type=sync` 加評估用的 `--policy.n_action_steps=10`，每個 chunk 從第 0 個動作開始執行，和模擬評估相同；代價是每 0.33 s 停頓一次推論的時間（約 0.25 s）。不用 RTC：它依推論花的步數跳過 chunk 開頭的動作，假設手臂這段時間在執行前一個 chunk；但每回合的第一個 chunk 之前手臂是停著的，而 MPS 上第一次推論約 16 步，手臂一開始就跳到 chunk 的第 16 個動作。

**相關檔案**

- `scripts/real/rollout_sim_lens.py`：照原樣執行 `lerobot-rollout`，只把每台相機的畫面換算到模擬的鏡頭。依 PEP 723 標頭用 `uv run` 執行。
- `courses/sim-to-real-so-101/mac/so_eval_remote.py`：可以參考的實機評估程式。它在實體 SO-100 或 SO-101 上評估遠端的 GR00T policy，policy 和連線方式跟麻將不同，但以下安全機制應該沿用：
  - 沒有 `--dry_run` 時，必須設定每步的移動上限 `--robot.max_relative_target`；
  - `--dry_run` 只查詢 policy、記錄規劃的動作，手臂不動；
  - 來回延遲超過 `--max_latency_s` 的 chunk 直接丟掉，因為它是根據過時的 observation 規劃的；
  - 連續失敗 N 次時手臂回到原位；
  - 超過 `--episode_time_s` 就停止，並寫出 JSON 摘要。
- `src/data/sim_to_lerobot.py`：資料集的單位是度數、夾爪 0 到 100。`so_eval_remote.py` 要求 `--robot.use_degrees=false`，那是課程資料集的單位；麻將的 checkpoint 要用 `use_degrees=true`，跟 `hold_pose.py` 一樣。

**指令**

還沒有。

### 4.5 夾爪摩擦

夾爪對牌的摩擦原本是 μ = 1.0，沿用 MuJoCo Menagerie，沒有出處，比期刊量到的 PLA 摩擦高好幾倍。2026-10-03 起暫用 PLA 文獻值的中段：靜摩擦 0.25、動摩擦 0.2，刻意偏低，讓模擬不會比實機更夾得住；理由見 [so_follower 的夾爪摩擦](../../assets/robots/so_follower/README_zh_hant.md#夾爪摩擦)。還沒實測。實機上若牌在夾爪間滑動或轉動，而模擬裡同樣的動作夾得住，就用斜面法量測，步驟、道具和分析腳本見 [experiments/friction](../friction/README_zh_hant.md)。

## 實作：ReachSingle

把 ReachSingle 從實體擺設一路做到實機評估。先讓模擬的參數和實機一致，再錄資料和訓練；相機或手臂模型有落差時，錄好的資料集和訓練好的 policy 都得重做。步驟 1 到 16 是驗證，有一步不通過就回頭修正擺設或模型，不要往下做。雲端步驟會計費，執行前先確認叢集與費用。[4.4](#44-實機評估尚未實作) 的程式還沒寫，實機的部分直接用 LeRobot 0.6.1 的指令，這些指令都還沒在實體手臂上跑過。

repository 的 uv 專案沒有裝 Feetech 伺服馬達的 SDK（`feetech-servo-sdk`、`pyserial`），所以接實體手臂的指令都寫成 `uv run --with 'lerobot[feetech]==0.6.1' ...`：只在 uv 的暫時環境加裝，不改 `pyproject.toml`。

### 實體擺設

1. 照[燈箱場景](../../assets/scenes/lightbox/README_zh_hant.md)擺設：燈箱外尺寸 90 × 55 × 61 cm、前方開口，手臂底板後緣和開口的長邊齊平，`shoulder_pan` 軸在燈箱中線、前緣後方 6.1 cm。C920 的支架照該 README「架設側面相機」的表格量好位置與俯角。拿掉牌架，鋪 A4 黑色泡棉墊（2 mm），確切位置在步驟 14 用疊圖對齊。實體擺不到模擬的位置時，改 `scripts/lightbox/build_lightbox.py` 的常數讓模擬遷就實體，不要放著不管。

### 關節校正

目標是讓實體手臂經 LeRobot 讀到的角度和模擬一致：兩邊的 0 度是同一個姿勢，轉向也相同。為什麼這樣做見[關節校正](#41-關節校正)。

2. 手臂接上 12 V 電源和 USB，用 `lerobot-find-port` 找出序列埠：照提示拔掉 USB 再按 Enter，它會印出消失的那個 port。再印出模擬的零點姿勢與各關節的正方向。

   ```sh
   uv run --with 'lerobot[feetech]==0.6.1' lerobot-find-port
   uv run scripts/real/so_follower_zero_pose.py
   ```

3. 印出[零點治具](../../assets/robots/so_follower/README_zh_hant.md#零點治具)：兩件支架在扭力關閉時把手臂撐在模擬的零點姿勢，只要把各節輕壓到 pad 上，不用量角度。治具只碰伺服馬達外殼和底座凸耳的前緣，同一組適用 SO-100 和 SO-101。兩件都用 PLA 直立列印，不需要支撐材，也不需要組裝。底座和兩件支架要放在同一個平面上，先拿掉泡棉墊；前支架底下差 0.5 mm，前臂就會傾斜 0.2°。

   ```sh
   uv run assets/robots/so_follower/fetch_so_arm.py
   uv run assets/robots/so_follower/build_zero_jig.py    # assets/robots/so_follower/zero_jig_rear.stl、zero_jig_front.stl
   uv run assets/robots/so_follower/check_zero_jig.py
   ```

4. 執行 `so_follower_home.py`，取新的 `id` `so100_sim`；它不會覆蓋已存在的校正檔。腳本依序提示三件事：
   1. 照[使用方式](../../assets/robots/so_follower/README_zh_hant.md#使用方式)把手臂放上兩件支架，確認每個 pad 都貼平、夾爪閉合後按 Enter。這一步設定 homing offset，讓零點姿勢讀成 2047。
   2. 抬起手臂、拿走支架並扶著手臂，按 Enter。接著它逐一印出每個關節的正方向，照著轉 10° 以上，讀到了就換下一個；夾爪是把它張開。
   3. 把每個關節慢慢推到兩端的機構限位，按 Enter。推的時候看著接線，線先拉緊就停在那裡；`wrist_roll` 往兩邊轉到線拉緊，或超過 150°。

   ```sh
   uv run scripts/real/so_follower_home.py --port <port> --id so100_sim
   ```

5. 看步驟 4 的輸出。它逐關節印出推到的限位和寫入的範圍，寫入的是[關節範圍](../../assets/robots/so_follower/README_zh_hant.md#關節範圍)的 ±100°、±100°、±90°、±95°、±150°，校正已經寫進馬達，也存在 `~/.cache/huggingface/lerobot/calibration/robots/so_follower/so100_sim.json`。
   - 出現 `note:`：實機的限位比表列範圍窄，要把 `assets/robots/so_follower/build_so_follower.py` 的 `JOINT_LIMITS_DEG` 改成同樣的值並重建，讓模擬一致。
   - 出現 "the encoder wrapped"：有關節從歸零的姿勢轉過了半圈，多半是 `wrist_roll` 轉太多，或步驟 4 按 Enter 時手臂沒放好。這時不會寫入，重做步驟 4。
   - 最後出現 `reversed:`：那些關節的轉向和模擬相反，degree 模式不能在校正檔裡反轉方向，要先停下來，在程式裡換算。

   之後連手臂一律用 `--robot.id=so100_sim`。

6. 即時讀出角度。校正在步驟 4 已經寫進馬達，連線時 LeRobot 不會再問；如果它問要不要用 `so100_sim` 的校正檔，按 Enter 寫入。接著扭力關閉，手臂會因重力垂下，先用手扶著。終端機持續印出六個關節的角度，按 Ctrl+C 結束。

   ```sh
   uv run --with 'lerobot[feetech]==0.6.1' python -c "
   import time
   from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
   robot = SOFollower(SOFollowerRobotConfig(port='<port>', id='so100_sim'))
   robot.connect()
   robot.bus.disable_torque()
   while True:
       obs = robot.get_observation()
       print('  '.join(f'{k[:-4]} {v:6.1f}' for k, v in obs.items()), end='\r')
       time.sleep(0.1)
   "
   ```

7. 開著步驟 6 的讀值檢查：把手臂放回零點治具上，五個手臂關節應讀到 0 度附近，閉合的夾爪接近 0。方向在步驟 4 已經檢查過，這裡都對，關節校正就完成了。

### 相機內參校正

目標是量出兩台相機在 640 × 480 下的視角，寫回模擬，讓資料集的畫面和實機相機看到的一樣大。模擬的相機是沒有畸變的針孔，只寫回視角；實體鏡頭的畸變和主點偏移目前沒有模擬。

兩台相機共用一塊 A4 棋盤，在 calib.io 的[棋盤格產生器](https://calib.io/pages/camera-calibration-pattern-generator)依下表產生：

| 欄位               | 值                                                   |
| ------------------ | ---------------------------------------------------- |
| Target Type        | Checkerboard                                         |
| Board Width [mm]   | 297                                                  |
| Board Height [mm]  | 210                                                  |
| Rows               | 8                                                    |
| Columns            | 11                                                   |
| Checker Width [mm] | 20                                                   |
| 存檔名稱           | `outputs/camera_calib/checkerboard_a4_11x8_20mm.pdf` |

用這個規格的理由：

- **11 × 8 格**：MathWorks 建議一邊偶數、一邊奇數，而且不要用正方形，才能在每張影像一致地判斷棋盤的方向和原點。內角點是 `calibrate_camera.py` 要找的 10 × 7 個，共 70 個，比 OpenCV 教學範例的 42 個多。
- **20 mm**：OpenCV 的 `findChessboardCorners` 需要棋盤外圍有白邊，約一格寬、越寬越好。11 × 8 格各加一格白邊要放進 A4，格寬最多 21 mm（(8 + 2) × 21 = 210）；取 20 mm，上下各留 25 mm、左右各留 38.5 mm，印表機偏移幾 mm 也不會吃掉白邊。
- **格子在畫面上夠大**：calib.io 建議棋盤正對相機時佔畫面面積一半以上，並傾斜到 ±45°。11 × 8 格佔 640 × 480 畫面的一半時，一格約 42 px，傾斜 45° 時短邊約 30 px，仍大於 `cornerSubPix(..., (11, 11), ...)` 的 23 × 23 px 搜尋視窗。格數再多，例如 13 × 10 格、16 mm，傾斜時只剩約 24 px，太接近視窗大小。這個推算只看棋盤佔畫面多少，和是哪台相機、距離多遠無關。

來源：[calib.io Calibration Best Practices](https://calib.io/blogs/knowledge-base/calibration-best-practices)、[MathWorks Calibration Patterns](https://www.mathworks.com/help/vision/ug/calibration-patterns.html)、OpenCV `calib3d.hpp` 中 `findChessboardCorners` 的說明。

8. 照上表在 calib.io 產生棋盤，勾選「Save pattern as PDF」後用表中的檔名存檔。預覽應該是橫 11 格、直 8 格；若變成 12 × 9 格，表示產生器把 Rows、Columns 當成內角點數，改填 7 和 10。列印時選「實際大小」或 100 %，不要選「符合頁面」。量一整排 11 格的總長再除以 11，得到一格的實際邊長。把紙貼在珍珠板或壓克力板這類平整的硬板上，不能翹起。

9. 找出相機的 index 並固定對焦。`lerobot-find-cameras` 會列出每台相機的 index，並把各拍到的一張圖存在 `outputs/captured_images/`，看圖就知道哪個是 `side_cam`、哪個是 `gripper_cam`；macOS 重新插拔 USB 後 index 可能改變，每次接相機都要再確認。C920 預設自動對焦，焦距會跟著對焦改變，所以校正前要用相機控制軟體關掉自動對焦，固定在約 37 cm，也就是鏡頭到墊子中央的距離。之後的評估也要維持同一個對焦；腕部 webcam 若能調焦，同樣固定。

   ```sh
   uv run lerobot-find-cameras opencv
   ```

10. 兩台相機各跑一次 `calibrate_camera.py`，`--square-mm` 填步驟 8 量到的邊長。畫面畫出棋盤角點時按 Space 存一張，存 20 到 30 張後按 `q`，程式會用存下的影像校正。拍的時候要有近有遠，近到棋盤約佔畫面一半，並傾斜到約 45°，讓棋盤碰到畫面的四邊和四角。`gripper_cam` 不用拆下來，拿棋盤在夾爪前方移動即可。

    ```sh
    uv run scripts/real/calibrate_camera.py outputs/camera_calib/side_cam \
      --camera <side_cam index> --square-mm <邊長>
    uv run scripts/real/calibrate_camera.py outputs/camera_calib/gripper_cam \
      --camera <gripper_cam index> --square-mm <邊長>
    ```

11. 檢查結果：終端機會印出每張的重投影誤差，以及整體的 RMS、fx、fy、視角，後者也存在各目錄的 `intrinsics.json`。RMS 在 0.5 px 以下算正常（常見的經驗值）；某張誤差特別大時，刪掉那張 PNG，再不加 `--camera` 重新校正。再把 `hfov_deg`、`vfov_deg` 和模擬目前的值比較：`side_cam` 垂直 42.36°、`gripper_cam` 水平 41.25°，是 2026-10-03 校正後寫回的；換了相機或對焦後差越多，越需要重新寫回。

    ```sh
    uv run scripts/real/calibrate_camera.py outputs/camera_calib/side_cam --square-mm <邊長>
    ```

12. 寫回模擬並重建 USD。`scripts/lightbox/build_lightbox.py` 的 `C920_VERTICAL_FOV_DEG` 改成 `side_cam` 的 `vfov_deg`；`assets/robots/so_follower/build_so_follower.py` 的 `WEBCAM_CAMERA["horizontal_aperture"]` 改成 2 × 3.6 × tan(`gripper_cam` 的 `hfov_deg` / 2)，`source` 一併註明是實測。拆掉 webcam 的夾式底座秤重，更新 `WEBCAM_MASS`。`fetch_so_arm.py` 只有第一次需要跑；改過的 script 和重建的 USD 一起 commit，之後錄的資料集才對得上。

    ```sh
    uv run assets/robots/so_follower/fetch_so_arm.py newton_robotstudio_so101 therobotstudio_wrist_cam_vinmooog
    uv run assets/robots/so_follower/build_so_follower.py
    uv run scripts/lightbox/build_lightbox.py
    ```

### 用小資料集驗證模擬

13. 用重建後的場景在本機錄 4 個回合的 pilot 資料集，當步驟 14、15 疊圖的參考。`compare_camera.py` 要用新場景渲染的畫面當參考，舊的資料集是用舊鏡頭渲染的，不能用。`record_reach.sh` 在 docker 的 Newton CPU image 裡跑 ReachSingle 的 scripted policy，不花錢；它和 Isaac Lab 用同一份 USD，幾何相同，所以畫面能拿來疊圖。結束時會印出每個回合是否成功，4 個都要成功。

    ```sh
    OUT_DIR=$PWD/dataset/sim_raw/reach_single_pilot bash scripts/newton/record_reach.sh --episodes 4
    PYTHONPATH=src uv run python -m data.sim_to_lerobot dataset/sim_raw/reach_single_pilot \
      --repo-id local/reach_single_pilot --root dataset/mahjong_newton/reach_single_pilot
    ```

    步驟 16 回放的 action 含有物理引擎依伺服模型算出的下垂補償，Newton 和 PhysX 的結果不一定相同，所以回放前改開 `isaaclab` 叢集錄同樣 4 個回合的 pilot，拉回本機。只跑一批，`isaaclab` 叢集先不要關。

    ```sh
    ACCEPT_EULA=Y skypilot/isaaclab/lab.sh up
    skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
      --task Mahjong-ReachSingle-SO101-v0 --num_envs 4 --episodes 4 --max_batches 1 \
      --root dataset/mahjong_isaac/reach_single_pilot --no-hdf5_compression
    skypilot/isaaclab/lab.sh pull dataset/mahjong_isaac/reach_single_pilot \
      dataset/mahjong_isaac/reach_single_pilot
    ```

14. 對齊 `side_cam`：以 Newton pilot 第 0 回合第 0 幀為參考，移動實體 C920，直到墊子和牆面的邊緣疊合。疊圖時順便調整泡棉墊的位置。按鍵 `1` 混合、`2` 疊邊緣、`3` 閃爍切換，用法見[對照實機相機](../../src/env/lightbox/README_zh_hant.md#對照實機相機)。對齊之後相機就不要再動。

    ```sh
    uv run scripts/real/compare_camera.py --camera <side_cam index> --key side_cam \
      --intrinsics outputs/camera_calib/side_cam/intrinsics.json \
      --dataset dataset/mahjong_newton/reach_single_pilot --episode 0 --frame 0
    ```

15. 驗證手臂的運動鏈和腕部相機：用 `hold_pose` 讓實體手臂停在 pilot 回合的最後一幀，此時夾爪正往下看二筒，再用 `compare_camera.py` 比對 `gripper_cam`。畫面疊不上時，可能是關節校正、SO-100 和 SO-101 的幾何差異，或腕部支架的位置有問題；支架的位置可以先用第 0 幀和 `fit_wrist_camera.py` 擬合，見[依實機畫面擬合支架](../../assets/robots/so_follower/README_zh_hant.md#依實機畫面擬合支架)。實拍畫面和模擬的方向相反，所以疊圖時加 `--rotate-180` 把它轉正。`hold_pose` 結束時會印出用上的修正量，也就是重力造成的下垂；模擬在零點姿勢的下垂是 `shoulder_lift` 1.93°、`elbow_flex` 1.59°（見[伺服馬達的影響](../../assets/robots/so_follower/README_zh_hant.md#影響)），差很多就表示伺服模型不準。

```sh
 uv run scripts/real/hold_pose.py \
   --port <port> --id so100_sim \
   --dataset dataset/mahjong_newton/reach_single_pilot --episode 0 --frame <last frame>
 uv run scripts/real/compare_camera.py --camera <gripper_cam index> --key gripper_cam \
   --intrinsics outputs/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
   --dataset dataset/mahjong_newton/reach_single_pilot --episode 0 --frame <last frame>
```

16. 在實機上回放 Isaac pilot 的 action，這是訓練前最後一道關卡。先用 `side_cam` 的疊圖（步驟 14 的指令，`--dataset` 改成 `dataset/mahjong_isaac/reach_single_pilot`）把實體二筒擺到該回合第 0 幀的位置，再回放；action 已含模擬依伺服模型算出的下垂補償，所以夾爪停得準，代表運動學、校正和伺服模型都對得上。用步驟 25 的標準判斷，4 個回合都通過才往下做。`lerobot-replay` 第一步就直接送出第 0 幀的目標，先把手臂擺到接近起始姿勢，並用 `max_relative_target` 限速。

    ```sh
    uv run --with 'lerobot[feetech]==0.6.1' lerobot-replay \
      --robot.type=so100_follower --robot.port=<port> \
      --robot.id=so100_sim --robot.max_relative_target=5 \
      --dataset.repo_id=local/reach_single_pilot \
      --dataset.root=dataset/mahjong_isaac/reach_single_pilot --dataset.episode=0
    ```

### 模擬：錄資料、訓練、評估

17. 錄 60 個成功回合到 `dataset/mahjong_isaac/reach_single`（見[錄製 HDF5](#13-錄製-hdf5)）。回合最長 15 秒，比 TrayRound 的 20 秒短，20 個環境應放得進 A40 的 48 GB。墊子上只有二筒，不需要做[牌面辨識的肉眼檢查](#牌面辨識的肉眼檢查)。

    ```sh
    skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
      --task Mahjong-ReachSingle-SO101-v0 --num_envs 20 --episodes 60 \
      --root dataset/mahjong_isaac/reach_single \
      --example_hdf5 dataset/mahjong_isaac/examples/reach_single.hdf5 --no-hdf5_compression
    ```

18. 把資料集拉回本機，用 Rerun 看幾個回合（見 [LeRobot 資料集](#15-lerobot-資料集)）。確認夾爪最後停在二筒正上方，兩台相機的畫面也都正常。

    ```sh
    skypilot/isaaclab/lab.sh pull dataset/mahjong_isaac/reach_single dataset/mahjong_isaac/reach_single
    uv run lerobot-dataset-viz --repo-id local/reach_single \
      --root dataset/mahjong_isaac/reach_single --episode-index 0
    ```

19. 在 `act-mahjong` 叢集訓練 ACT 50,000 步（見[訓練 ACT](#21-訓練-act)）。TrayRound 用同樣設定約 80 分鐘、1 美元。`-i 30` 讓叢集閒置 30 分鐘才關，留時間下載 checkpoint。

    ```sh
    sky launch -c act-mahjong --secret WANDB_API_KEY \
      --env DATASET=mahjong_isaac/reach_single --env TRAIN_ARGS="--steps=50000" \
      -i 30 --down skypilot/train_act.yaml
    ```

20. 下載最後一個 checkpoint，再關掉訓練叢集（見 [Checkpoint](#22-checkpoint)）。之後模擬和實機評估都用同一個 `pretrained_model`。

    ```sh
    rsync -a act-mahjong:sky_workdir/outputs/lerobot/<job name>/checkpoints/050000 \
      outputs/lerobot/<job name>/checkpoints/
    sky down act-mahjong
    ```

21. 在 `isaaclab` 叢集評估 50 回合，ACT 要加 temporal ensembling（見 [lerobot-eval](#31-lerobot-eval)）。結束時會自動拉回 `outputs/eval/` 並印出成功率，把它補進[評估結果](#33-評估結果)。做完就關掉叢集。

    ```sh
    skypilot/isaaclab/lab.sh eval \
      outputs/lerobot/<job name>/checkpoints/050000/pretrained_model \
      Mahjong-ReachSingle-SO101-v0 --num_envs 25 --n_episodes 50 \
      --eval_arg=--policy.n_action_steps=1 --eval_arg=--policy.temporal_ensemble_coeff=0.01
    skypilot/isaaclab/lab.sh down
    ```

### 實機評估

22. 墊子上只放一張二筒，正面朝上。每回合換一次牌的位置和方向，範圍以資料集裡二筒出現過的位置為準。相機和墊子維持步驟 14 對齊後的位置。

23. 先用 `base` 模式跑一個 15 秒的回合，手放在電源開關旁邊。`--robot.max_relative_target` 限制每步最多動幾度，先設小一點；相機的 key 要和資料集一樣是 `side_cam`、`gripper_cam`。手臂一有撞到燈箱、相機支架或線材的跡象，就立刻斷電。

    ```sh
    uv run --with 'lerobot[feetech]==0.6.1' lerobot-rollout --strategy.type=base \
      --policy.path=outputs/lerobot/<job name>/checkpoints/050000/pretrained_model \
      --policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01 \
      --robot.type=so100_follower --robot.port=<port> --robot.id=so100_sim \
      --robot.max_relative_target=5 \
      --robot.cameras="{side_cam: {type: opencv, index_or_path: <side_cam index>, width: 640, height: 480, fps: 30}, gripper_cam: {type: opencv, index_or_path: <gripper_cam index>, width: 640, height: 480, fps: 30, rotation: 180}}" \
      --task="Move the gripper above the 2 of dots tile." --duration=15
    ```

24. 改用 `episodic` 模式連跑 10 回合，每回合 15 秒；回合之間手臂回到起始姿勢，有 20 秒可以換牌的位置。過程錄成 LeRobot 資料集，存在 `outputs/real_eval/reach_single`，不上傳。右方向鍵提早結束回合，左方向鍵捨棄並重錄。

    ```sh
    uv run --with 'lerobot[feetech]==0.6.1' lerobot-rollout --strategy.type=episodic \
      <和步驟 23 相同的 --policy.* 與 --robot.* 參數> \
      --dataset.repo_id=local/real_reach_single --dataset.root=outputs/real_eval/reach_single \
      --dataset.single_task="Move the gripper above the 2 of dots tile." \
      --dataset.num_episodes=10 --dataset.episode_time_s=15 --dataset.reset_time_s=20 \
      --dataset.push_to_hub=false
    ```

25. 實機沒有自動的成功判定，每回合結束時照 `tile_reached()` 的標準用尺量。兩片夾墊中間的點要在二筒中心水平 12 mm 內，高度在牌面上方 11.5 到 41.5 mm（離牌中心 20 到 50 mm），二筒被推動不超過 5 mm。逐回合記下結果，和步驟 21 的模擬成功率並列比較。

## 其他相關檔案

| 類別           | 路徑                                                                                     | 內容                                                                                                                  |
| -------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| 麻將牌         | [`assets/objects/mahjong/`](../../assets/objects/mahjong/README_zh_hant.md)              | 42 種牌面與 144 張牌的 USD；場景用 `red_zhong.usdc` 和 `tiles/` 下的單張牌                                            |
| 托盤           | `assets/objects/tray/`                                                                   | 牌形（`rect_5x3mm`）和圓形（`round_5mm`）托盤的 STL 與 USD                                                            |
| 牌架           | `assets/objects/rack/`                                                                   | 麻將牌架的 STL 與 USD                                                                                                 |
| 場景           | [`assets/scenes/lightbox/`](../../assets/scenes/lightbox/README_zh_hant.md)              | 燈箱、泡棉墊，以及各任務的場景 USD                                                                                    |
| Isaac Lab 資產 | `assets/scenes/lightbox/lab/`                                                            | 靜態場景（`env_open`、`env_rack`）、牌、托盤的 wrapper，以及各任務的 `layout.json`                                    |
| 產生腳本       | [`scripts/`](../../scripts/README_zh_hant.md)                                            | `mahjong/rebuild_mahjong.py`（牌）、`lightbox/build_trays.py`、`lightbox/build_rack.py`、`lightbox/build_lightbox.py` |
| Isaac Lab task | `src/env/lightbox/isaaclab/`                                                             | `__init__.py` 註冊、`env_cfg.py` 環境設定、`layout.py` 讀配置                                                         |
| 場景檢查       | `src/env/lightbox/isaaclab/`                                                             | `smoke.py` 檢查靜置時的漂移、`check_kinematics.py` 比對 link 位姿和 IK model 的 FK                                    |
| Newton         | `src/env/lightbox/newton/`                                                               | `scene.py` 場景與 viewer、`record_*.py` 錄 npz                                                                        |
| 建置紀錄       | [`src/env/lightbox/notes/`](../../src/env/lightbox/notes/2026-10-01-isaaclab-bringup.md) | Isaac Lab 任務的建置過程、問題與解法                                                                                  |
