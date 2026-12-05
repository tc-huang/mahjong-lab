# 本機 VLM 認麻將牌與答麻將題：oMLX 上的 Qwen4-35B-A3B（2026-12-05）

目標：看一個在 MacBook Pro 上跑的現成 VLM，認不認得這個專案的 42 種牌面、能不能從 `front_cam` 畫面找到指令說的牌，以及懂不懂台灣 16 張麻將的胡牌規則。模型是 oMLX 0.8.5 提供的 `Qwen4-35B-A3B-oQ6e-mtp`，290 題，每題分別關掉與打開 thinking 各問一次。程式、題目、正解與模型的原始回答在 [`benchmarks/vlm_omlx_20261205/`](benchmarks/vlm_omlx_20261205/README.md)。

## 結論

1. **打開 thinking，單張牌幾乎都認得。** Isaac Sim 畫面裁出的單張牌 56/56，指出指令要的牌 39/40（中位誤差 2.4 px）；乾淨的牌面貼圖 40/42。關掉 thinking 時是 52/56、36/40、33/42。
2. **整張畫面一次列出 7 張牌最弱：thinking 72.5 %，關掉 17.5 %。** thinking 的 11 題錯誤全是某一張牌認錯，順序沒錯過（牌組對的 29 題 Kendall tau 都是 1.0）；錯的主要是東（認成西、南、北或索子）和二萬（認成一萬、三萬、八萬），同樣這幾種牌裁出來單獨問時是 100 %。關掉 thinking 時，牌組對的 19 題裡有 12 題順序錯。
3. **規則題要靠 thinking。** 判斷 17 張是否胡牌，thinking 40/40，關掉 27/40，而且 20 手不胡的牌有 10 手答胡（另 1 手答胡但格式解析失敗）。列出 16 張聽哪些牌，thinking 26/30（F1 0.942），關掉 2/30（F1 0.357）。
4. **小圖上的花牌、季牌最難。** 牌面縮到 24 px 寬時，thinking 也只有 35/42，錯的 7 題有 5 題是花或季；關掉 thinking 時另外常把三索、四索、九索看成同數字的筒子。
5. **代價是時間。** 關掉 thinking 整批約 2 分鐘，平均每題 25 個輸出 token；打開約 38 分鐘、31 萬個 token，聽牌題每題平均 73 s、5,000 個 token，有 1 題寫滿 16,000 token 沒答完。
6. 這些數字只說明模擬渲染的牌，題數也少（每個 task 30 到 56 題，1 題約 2 到 3 個百分點）。實機畫面、開放詞彙、和 policy 的整合都還沒測。

![各 task 的準確率，no_think 與 think](benchmarks/vlm_omlx_20261205/figures/accuracy_by_task.webp)

## 環境

| 項目       | 值                                                                                                                                                                                                          |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 機器       | MacBook Pro 16 吋，Apple M5 Max，128 GB unified memory，macOS 27.2.1                                                                                                                                        |
| 推論伺服器 | oMLX 0.8.5（Homebrew），`http://127.0.0.1:8000/v1`，OpenAI 相容的 `/v1/chat/completions`                                                                                                                    |
| 模型       | `Qwen4-35B-A3B-oQ6e-mtp`，目錄 `~/.omlx/models/mlx-community/Qwen4-35B-A3B-oQ6e-mtp`（45 GB）；Qwen/Qwen4-35B-A3B 的 oQ6e 混合精度量化，語言部分平均 6.665 bits/weight，vision encoder 為 BF16，含 MTP head |
| 模型設定   | oMLX 的 model settings：`temperature` 1.0、`top_p` 0.95、`top_k` 20、`enable_thinking` true、`mtp_enabled` true、`vlm_mtp_enabled` false、`trust_remote_code` true                                          |
| 伺服器設定 | `scheduler.max_concurrent_requests` 2；`memory.prefill_memory_guard` true，`memory_guard_tier` balanced，`soft_threshold` 0.85，`hard_threshold` 0.95；`sampling.max_context_window` 32768                  |
| 請求       | `temperature` 0（蓋過模型設定的 1.0），`max_tokens` no_think 1024、think 16000，`chat_template_kwargs.enable_thinking` false 或 true；2 個請求並行，每題問一次                                              |
| 程式       | main 的 `8c8142b`；repository 的 uv 環境（Python 3.12、numpy 2.2.6、pandas 2.3.3、Pillow 12.3.0），ffmpeg 9.0.2 擷取影格                                                                                    |

設定值讀自 `~/.omlx/settings.json` 與 `model_settings.json`；API key 與 secret key 沒有寫進任何檔案。模型的量化說明來自模型目錄裡的 `README.md`（第 2 級，量化者附的說明；沒有另外驗證每層的位元數）。

## 資料

- **牌面：** `assets/objects/mahjong/textures/*.png`，42 種，512 × 512。圖案改自 Cangjie6 的 Mahjong_eg_TW.jpg，CC BY-SA 4.0，見 [ARTWORK_NOTICE.md](../../assets/objects/mahjong/ARTWORK_NOTICE.md)；這份紀錄的圖含有這些圖案的縮圖，沿用同一授權。
- **場景：** Hub 上的 [`tc-huang-mahjong/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5`](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5)，revision `29ba55cd1c174e7422bef6a7533a5771e6fdad00`，取每個回合 `front_cam`（640 × 480）的第 0 幀。正解來自同一幀的 `scene.tile_pose` 與 `scene.tile_face`。這個資料集的相機固定（`scene.plan.cam_shift` 為 0），7 張牌是 twos 的七種：二萬、二筒、二索、東、中、發、白。
- **像素位置：** 用一個 homography 把桌面上的牌心 (x, y) 對到 `front_cam` 像素。手動標出第 50 回合第 0 幀 7 張牌的牌面中心來擬合，最大殘差 3.7 px；再把它畫到第 123、777 回合上目視確認（下圖）。這是手標的近似，不是相機的內外參。

![homography 檢查：第 50 回合手標點與擬合點，第 123、777 回合的投影](benchmarks/vlm_omlx_20261205/figures/homography_check.webp)

## 題目與評分

`build_items.py` 用 `random.Random(0)` 產生全部題目。辨識題的 prompt 都附上 42 個 id 的封閉詞彙（id 加中文名），要求只回 JSON；評分取回答裡最後一個能解析的 JSON 物件。

| task          | 題數 | 輸入                                                                                                                          | 正確的條件                                                     |
| ------------- | ---- | ----------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| `face_full`   | 42   | 每種牌面的 512 × 512 貼圖                                                                                                     | `tile` 等於正解                                                |
| `face_small`  | 42   | 同一張貼圖縮到 24 px 寬（bilinear），再放大 8 倍（bicubic）                                                                   | 同上                                                           |
| `scene_crop`  | 56   | 前 150 個打亂後的回合裡，以投影中心裁 96 × 96、放大到 288；最近的鄰牌至少 85 px，每種牌 8 張                                  | 同上                                                           |
| `scene_order` | 40   | 整張 640 × 480 畫面，由左到右列出 7 張牌；只用排序後相鄰牌心水平距離都至少 30 px 的回合                                       | 列表完全相同；另記牌組對（排序後相同）的比例與 Kendall tau     |
| `scene_point` | 40   | 同樣 40 張畫面，給錄製時的指令（例如 "Pick up the Two Bamboo tile and place it in the tray."）加中文名，要求 0 到 1000 的座標 | 離預測點最近的投影牌心是目標牌，且距離小於 35 px；另記像素誤差 |
| `hand_win`    | 40   | 17 張的手牌：20 手隨機胡牌，20 手把一張換掉、確認不胡                                                                         | `win` 等於正解                                                 |
| `hand_wait`   | 30   | 隨機胡牌拿掉一張成 16 張，列出所有能胡的牌（扣掉已有 4 張的）                                                                 | 集合完全相同；另記 F1                                          |

- 胡牌只算標準型 5 組加 1 對，不算花、槓與特殊牌型；產生時限制每種最多 4 張、對子少於 6 個。聽牌題有 12 題聽 1 張、15 題聽 2 張、3 題聽 3 張。
- **麻將題是合成的。** 題目和答案都由 `build_items.py` 產生，答案由它的 `is_win` 檢查器算出，不是取自現有的資料集或題庫。
- 圖片不進 git；`build_items.py` 會重建，和這次用的逐位元組相同（見[重現](#重現)）。

![模型看到的輸入：裁切、原始貼圖、縮小的貼圖](benchmarks/vlm_omlx_20261205/figures/inputs_montage.webp)

### Prompt

完整的 prompt 在 [`items.jsonl`](benchmarks/vlm_omlx_20261205/items.jsonl) 的 `prompt` 欄位，產生方式見 [`build_items.py`](benchmarks/vlm_omlx_20261205/build_items.py)。`<VOCAB>` 代表 42 行 `- characters_1 (一萬)` 形式的詞彙，前面一行是 `Allowed tile ids (id followed by its Chinese name):`。

```text
[face_full, face_small]
This is the face of one mahjong tile. Which tile is it?
<VOCAB>
Reply with JSON only: {"tile": "<id>"}

[scene_crop]
This is a cropped photo of one mahjong tile lying on a table; it may be rotated. Which tile is it?
<VOCAB>
Reply with JSON only: {"tile": "<id>"}

[scene_order]
The image shows a robot workspace with exactly 7 mahjong tiles on a black mat. Identify every tile and list them from left to right by the horizontal position of each tile's centre in the image.
<VOCAB>
Reply with JSON only: {"tiles": ["<id>", ...]}

[scene_point]
The image shows 7 mahjong tiles on a black mat. The robot's instruction is: "Pick up the Two Bamboo tile and place it in the tray." (二索). Point to the centre of that tile. Give coordinates normalised to 0-1000 for both x (left to right) and y (top to bottom).
Reply with JSON only: {"point": [x, y]}

[hand_win]
Rules: Taiwanese 16-tile mahjong. A winning hand has 17 tiles forming 5 melds plus 1 pair. A meld is a pung (three identical tiles) or a chow (three consecutive numbers in the same suit: 萬, 筒 or 索; honour tiles 東南西北中發白 cannot form chows). Ignore flowers, kongs and special hands. Each tile exists 4 times.
Hand (17 tiles): 五萬 六萬 七萬 三筒 三筒 四筒 四筒 四筒 四筒 五筒 六筒 一索 二索 三索 七索 七索 七索
Is this a winning hand?
Reply with JSON only: {"win": true} or {"win": false}

[hand_wait]
<same Rules line>
Hand (16 tiles): <tiles>
This hand is one tile from winning. List every tile that would complete it.
<VOCAB>
Reply with JSON only: {"waits": ["<id>", ...]}
```

## 結果

| task          | no_think                          | think                                                      |
| ------------- | --------------------------------- | ---------------------------------------------------------- |
| `face_full`   | 33/42（78.6 %）                   | 40/42（95.2 %）                                            |
| `face_small`  | 33/42（78.6 %）                   | 35/42（83.3 %）                                            |
| `scene_crop`  | 52/56（92.9 %）                   | **56/56（100 %）**                                         |
| `scene_point` | 36/40（90.0 %），中位誤差 3.4 px  | 39/40（97.5 %），中位誤差 2.4 px                           |
| `scene_order` | 7/40（17.5 %），牌組對 47.5 %     | 29/40（72.5 %），牌組對 72.5 %，牌組對時 Kendall tau 1.000 |
| `hand_win`    | 27/40（67.5 %），1 題格式解析失敗 | **40/40**                                                  |
| `hand_wait`   | 2/30（6.7 %），F1 0.357           | 26/30（86.7 %），F1 0.942，1 題寫到 token 上限             |
| 平均輸出      | 8 到 56 tokens                    | 224 到 5,000 tokens                                        |

- `scene_point` 的平均誤差：no_think 15.7 px（被 3 題指錯牌的拉高），think 4.6 px。最近的牌是目標牌的比例：no_think 36/39（另 1 題格式不對），think 40/40。
- `scene_order` 每題 7 張裡認對幾種：no_think 平均 91.1 %，think 95.7 %。
- 這張表由 `score.py` 從提交的原始回答算出，輸出見[重現](#重現)。

## 錯誤分析

### 整張畫面列牌（`scene_order`）

think 的 11 題錯誤，每題都是 1 到 2 張牌認錯，順序全對：

| 正解         | 認成（題數）                     |
| ------------ | -------------------------------- |
| 東（6 題）   | 西 2、南 1、北 1、一索 1、二索 1 |
| 二萬（5 題） | 一萬 3、三萬 1、八萬 1           |
| 中（1 題）   | 五萬 1                           |

同一批牌面的裁切題（`scene_crop`，每種 8 張）think 全對，所以模型單獨看得懂這些牌。差別在輸入：裁切題把牌放大 3 倍、只有一張；整張畫面裡一張牌約 50 px，旁邊還有 6 張。錯的幾乎都是東認成別的風、二萬認成數字不同的萬子，也就是字形相近、要看細部筆畫的牌；這次沒有再做實驗分開解析度與張數的影響。

![C_ep57（think）：二萬認成一萬，東認成一索](benchmarks/vlm_omlx_20261205/figures/scene_order_C_ep57_think.webp)

no_think 的 33 題錯誤分兩種：12 題牌組對但順序錯（8 題是兩張對調，其餘是 3 到 4 張輪換），21 題牌組不對，最常漏掉發（7 次）與二筒（6 次），多出一索（6 次）與一萬（5 次）。

### 指出目標牌（`scene_point`）

no_think 錯 4 題：D_ep11 與 D_ep438 指到別張牌上（發指成二索、中指成發，離錯的那張牌心 1 到 2 px，所以是認錯牌，不是定位不準），D_ep491 指到離最近的牌（中）83 px、離目標二筒 184 px 的位置，D_ep30 回了 `{"point_2d": [...]}`，鍵名不對。think 只錯 D_ep211：最近的牌是目標二索，但離牌心 82 px，超出 35 px。

![D_ep11：no_think 指到二索，think 指到發的中心](benchmarks/vlm_omlx_20261205/figures/scene_point_D_ep11.webp)

### 單張牌面（`face_full`、`face_small`、`scene_crop`）

| 設定                | 錯的題目（正解 → 回答）                                                               |
| ------------------- | ------------------------------------------------------------------------------------- |
| no_think full（9）  | 二筒→四筒、三索→三筒、四索→四筒、九索→九筒、白→八筒、蘭→一索、菊→梅、竹→四索、夏→二索 |
| no_think small（9） | 三索→三筒、四索→八索、九索→九筒、蘭→梅、菊→梅、竹→四萬、春→五筒、夏→二萬、冬→春       |
| think full（2）     | 蘭→二索、夏→蘭                                                                        |
| think small（7）    | 六索→三索、八索→二萬、菊→梅、竹→四萬、春→一索、夏→梅、冬→春                           |
| no_think crop（4）  | 二索→二筒 2、二索→白 2                                                                |

- 花牌、季牌的角落有小數字與一個字（例如「蘭 2」），縮小後只剩花的輪廓，最常被讀成梅或其他花。
- no_think 會把索子讀成數字相同的筒子（3、4、9），think 的 full 沒有這種錯。
- think 的 crop 全對，`scene_crop` 只含 twos 七種，比 42 種的貼圖題容易。

### 麻將題（`hand_win`、`hand_wait`）

- no_think 的 `hand_win` 偏向答胡：20 手不胡的有 10 手答 `true`，F_28 先答 `{"win": true}` 再附一段拆牌說明，說明裡的括號讓解析失敗，也算錯；20 手胡的有 2 手答 `false`。think 40 題全對。
- no_think 的 `hand_wait` 多半列太多：30 題裡 28 題多列了不會胡的牌，16 題漏列了會胡的牌，只有 G_14 與 G_20 完全對。
- think 錯 4 題：G_4、G_6 聽 3 張只列 2 張（漏北與一索），G_25 聽 2 張只列 1 張（漏白）；G_2 推理寫滿 16,000 token（221 s）還沒給答案。

## 時間與資源

| 項目                     | no_think                    | think                                                |
| ------------------------ | --------------------------- | ---------------------------------------------------- |
| 整批牆鐘時間（290 題）   | 約 2 分鐘（03:22 到 03:24） | 約 38 分鐘（03:24 到 04:02），另外重跑 6 題約 1 分鐘 |
| 各請求耗時加總           | 238 s                       | 4,545 s                                              |
| 輸出 tokens 合計         | 7,180                       | 310,311                                              |
| 每題平均耗時             | 0.6 到 1.2 s                | 3.3 s（crop）到 72.8 s（聽牌）                       |
| 單一請求生成速度（中位） | 27 到 81 tok/s              | 70 到 88 tok/s                                       |

- 兩個請求並行，think 的整體吞吐約 310,311 / 2,270 s ≈ 137 tok/s，接近每個請求約 70 tok/s 的兩倍。no_think 的回答太短，速度數字主要反映 prefill 與首 token 延遲。
- 本機推論，沒有雲端費用；只有電費與佔用這台電腦的時間。
- **記憶體守門中斷了 6 個請求。** 第一次 think 執行時，C_ep90、D_ep90、C_ep726、D_ep726、C_ep882、C_ep704 被 oMLX 的 memory guard 在 prefill 中途中止（4 題是 `process memory limit exceeded`，abort 門檻分別為 46.6 GB 與 29.8 GB；2 題是 HTTP 507 Insufficient Storage）。依錯誤訊息，在 120 GB 的靜態上限下，macOS 與其他程式只留給 oMLX 31.9 到 49.7 GB，所以門檻隨當時其他程式的用量變動。這不是模型的錯誤：把這 6 題的紀錄刪掉後單獨重跑，表裡用的是重跑的結果；中止的紀錄留在 [`results_think_aborted.jsonl`](benchmarks/vlm_omlx_20261205/results_think_aborted.jsonl)。

## 限制

- **只有模擬渲染的牌。** 畫面全來自 Isaac Sim 的同一個場景、同一個相機位置、twos 七種牌；實機的光線、模糊、反光與其他 35 種牌在場景裡的表現都沒測。
- **題數少。** 每個 task 30 到 56 題，1 題就是 1.8 到 3.3 個百分點；沒有重複執行，也沒有信賴區間。
- **溫度 0 也不完全可重現。** 2026-12-05 對 no_think 的 5 題重問，3 題回答逐字相同，C_ep87 有 1 張牌從一索變成八索（兩次都錯），D_ep87 的座標差 2 到 3 個單位（兩次都對）。可能來自並行請求的批次、MTP 或 prefix cache，沒有追查。
- **封閉詞彙。** prompt 列出全部 42 個 id，等於 42 選 1；開放式問「這是什麼牌」會更難。
- **手標的 homography。** 7 個點、最大殘差 3.7 px，只在固定相機下成立；`scene_point` 的 35 px 門檻和 `scene_order` 的 30 px 間距都建立在它上面。
- **合成的麻將題。** 只考標準型、不含花與槓；答案由 `build_items.py` 自己的檢查器算出，沒有用第二個實作交叉驗證。
- **單一模型、單一量化。** 沒和其他 VLM、其他量化或 BF16 原版比較；模型設定的 `top_p`、`top_k` 在 `temperature` 0 時是否還有作用，沒有查證 oMLX 的實作。

## 重現

在 repository 根目錄、既有的 uv 環境裡（需要 `ffmpeg`），完整步驟見 [bench 的 README](benchmarks/vlm_omlx_20261205/README.md#reproduce)：

```sh
BENCH=$PWD/experiments/mahjong/benchmarks/vlm_omlx_20261205
WORK=outputs/vlm_omlx
uv run --no-sync python $BENCH/build_items.py --out-dir $WORK
cmp $WORK/items.jsonl $BENCH/items.jsonl && echo items identical
(cd $WORK/img && shasum -a 256 -c --quiet $BENCH/img_sha256.txt) && echo images identical
uv run --no-sync python $BENCH/score.py
uv run --no-sync python $BENCH/run.py --mode no_think --work-dir $WORK
uv run --no-sync python $BENCH/run.py --mode think --work-dir $WORK
uv run --no-sync python $BENCH/make_figures.py --work-dir $WORK
```

2026-12-05 寫這份紀錄時的檢查：

- 把原始腳本整理成上面的版本後，重建的 `items.jsonl` 和原本的逐位元組相同（原本的圖片路徑是暫存目錄的絕對路徑，換成相對路徑 `img/...` 後比對；SHA-256 `136e7c73…2353f`），190 張圖片也全部相同。
- `score.py` 對提交的回答算出的結果，和原始腳本的輸出逐行相同（只有模式名稱改成 `no_think`，原名會被 repository 的 typos 檢查擋下）：

```text
== no_think (290 answers)
face_small     acc 0.786 (33/42)  mean out tokens 8  parse fails 0
face_full      acc 0.786 (33/42)  mean out tokens 8  parse fails 0
scene_crop     acc 0.929 (52/56)  mean out tokens 8  parse fails 0
scene_point    acc 0.900 (36/40)  mean out tokens 24  parse fails 0
scene_order    acc 0.175 (7/40)  mean out tokens 54  parse fails 0
hand_win       acc 0.675 (27/40)  mean out tokens 56  parse fails 1
hand_wait      acc 0.067 (2/30)  mean out tokens 24  parse fails 0
   scene_point_err_px: 15.747 (median 3.4)
   scene_point_nearest_is_target: 0.923
   scene_order_setok: 0.475
   scene_order_faces_found: 0.911
   scene_order_kendall: 0.895
   hand_wait_f1: 0.357
== think (290 answers)
face_small     acc 0.833 (35/42)  mean out tokens 427  parse fails 0
face_full      acc 0.952 (40/42)  mean out tokens 416  parse fails 0
scene_crop     acc 1.000 (56/56)  mean out tokens 224  parse fails 0
scene_point    acc 0.975 (39/40)  mean out tokens 882  parse fails 0
scene_order    acc 0.725 (29/40)  mean out tokens 1362  parse fails 0
hand_win       acc 1.000 (40/40)  mean out tokens 564  parse fails 0
hand_wait      acc 0.867 (26/30)  mean out tokens 5000  parse fails 1
   scene_point_err_px: 4.631 (median 2.4)
   scene_point_nearest_is_target: 1.000
   scene_order_setok: 0.725
   scene_order_faces_found: 0.957
   scene_order_kendall: 1.000
   hand_wait_f1: 0.942
```

（混淆清單省略；`scene_point_nearest_is_target` 的分母是能解析出座標的題數，no_think 為 39。）

- `run.py` 對本機伺服器重問 no_think 的 5 題（A_full_characters_1、B_ep439_0、C_ep87、D_ep87、F_1），請求都成功，結果見上面的[限制](#限制)。
