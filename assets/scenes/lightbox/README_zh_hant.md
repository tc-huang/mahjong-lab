# 燈箱場景

[English](README.md) | 繁體中文

仿照 NVIDIA [Sim-to-Real-SO-101-Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop) 建立的 SO-101 桌面場景：一個前方開口、頂部有燈的燈箱，手臂前方一塊黑色墊子，墊子上放一個物件。三個 USD 檔都是程式產生的；要修改請改 `scripts/lightbox/build_lightbox.py` 再重新建置，不要直接改檔案。

![The light box on its stand, rendered with Blender Cycles](preview.jpg)

![SO-101 in the light box](preview_box.jpg)

![The foam pad and the mahjong tile](preview_pad.jpg)

| 牌形托盤                              | 圓形托盤                              |
| ------------------------------------- | ------------------------------------- |
| ![Tile-shaped tray](preview_tray.jpg) | ![Round tray](preview_tray_round.jpg) |

| 麻將牌架，兩張牌的手牌            | 從開口端看牌架的剖面                  |
| --------------------------------- | ------------------------------------- |
| ![Mahjong rack](preview_rack.jpg) | ![Rack profile](preview_rack_end.jpg) |

![Five tiles on the pad and the empty rack](preview_sequence.jpg)

```
uv run assets/robots/so_follower/fetch_so_arm.py newton_robotstudio_so101 therobotstudio_wrist_cam_vinmooog   # once; not committed
uv run assets/robots/so_follower/build_so_follower.py                    # the arm with its wrist webcam
uv run scripts/lightbox/build_c920.py                              # the side camera's body
uv run scripts/lightbox/build_trays.py                             # tray STL and USD
uv run scripts/lightbox/build_rack.py                              # rack STL and USD
uv run scripts/lightbox/build_lightbox.py                          # rebuild the USD
blender --background --factory-startup --python scripts/lightbox/render_lightbox_blender.py
bash scripts/newton/newton_view.sh lightbox                      # simulate and orbit on http://localhost:8080
bash scripts/newton/newton_view.sh pick_place                    # watch the scripted policy (see below)
bash scripts/newton/newton_view.sh stand_tile                    # watch the tile being stood up (see below)
bash scripts/newton/newton_view.sh hand                          # watch a hand of two being set up (see below)
bash scripts/newton/newton_view.sh rack --task rack_one          # watch one tile set in the rack
bash scripts/newton/newton_view.sh rack                          # watch a hand being set up in the rack (see below)
bash scripts/newton/newton_view.sh rack --task pick              # watch one tile picked out of five into the rack
bash scripts/newton/newton_view.sh rack --task sequence          # watch three of five set in the rack in order
```

要在沒有 viewer 的情況下檢查物理，請在 `isaaclab3-newton-cpu:c9f9e22` image 裡執行 `python -m env.lightbox.newton.scene --headless`（`PYTHONPATH` 設為 `src/`）。它會用 Newton 的 MuJoCo solver 模擬 2 秒，確認手臂在目標經 `ServoFeedforward` 補償後維持姿勢、牌留在墊子上、兩台相機都能渲染並看到該看的東西，接著把牌分別投到每個托盤的目標位置和偏離目標的位置，確認 `tile_seated()` 的判定結果。在 viewer 加上 `--tray round_5mm` 可以顯示圓形托盤。

| 檔案                                   | 內容                                                                               |
| -------------------------------------- | ---------------------------------------------------------------------------------- |
| `lightbox.usda`                        | 五片白色硬質 PP 板和燈管                                                           |
| `foam_pad.usda`                        | 一張 A4（29.7 × 21 cm）、2 mm 厚的黑色泡棉墊                                       |
| `scene.usda`                           | 一個台座、放在上面的燈箱、手臂、墊子、一張紅中、一個托盤和兩台相機                 |
| `preview.usda`                         | `scene.usda` 再加上第二張已放進托盤的牌；預覽圖載入這個檔，訓練用的是 `scene.usda` |
| `scene_stand.usda`                     | 拿掉托盤的 `scene.usda`，用來把牌立起來；墊子位置不變                              |
| `scene_hand.usda`                      | `scene_stand.usda` 再加一張青發，用來把兩張牌並排立起來                            |
| `scene_rack_one.usda`                  | `scene_stand.usda` 再加上麻將牌架，用來把一張牌立進牌架、靠著端擋                  |
| `scene_rack.usda`                      | `scene_hand.usda` 再加上麻將牌架，用來把兩張牌當作手牌立進牌架                     |
| `scene_pick.usda`                      | 牌架和墊子上的五張牌，用來只把二萬放進牌架                                         |
| `scene_sequence.usda`                  | 和 `scene_pick.usda` 相同的配置，用來依序把一萬、二萬、三萬放進牌架                |
| `preview_rack.usda`                    | 兩張牌都放進牌架的 `scene_rack.usda`，用於牌架的預覽圖                             |
| [`objects/tray/`](../../objects/tray/) | 可列印的托盤（STL，單位為公釐），以及同樣的托盤用於模擬                            |
| [`objects/rack/`](../../objects/rack/) | 可列印的麻將牌架（STL，單位為公釐），以及同樣的牌架用於模擬                        |
| [`objects/c920/`](../../objects/c920/) | 由 `scripts/lightbox/build_c920.py` 繪製的 Logitech C920 webcam，作為側面相機      |

座標系：`lightbox.usda` 和 `foam_pad.usda` 的原點在底面中心；`scene.usda` 的原點在地面上、台座中心的正下方。三者都是 +z 朝上，+x 從開口的前方指向後牆，長邊沿 y 方向。在場景中，燈箱底板位於 z = 0.605 m。

| 物件   | 位置                                                                                                                                                                             | 物理                                  |
| ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| 台座   | 90 × 55 × 60 cm 的灰色方塊，和燈箱底面一樣大                                                                                                                                     | static                                |
| 燈箱   | 放在台座上；外尺寸 90（y）× 55（x）× 61（z）cm，板厚 5 mm，前方開口                                                                                                              | static；頂板沒有 collider             |
| SO-101 | 開口長邊的中央，底板後緣和長邊齊平（驅動板支架突出 8.6 mm），面向 +x                                                                                                             | 自己的 fixed joint 和 MuJoCo actuator |
| 泡棉墊 | 橫向擺放，以手臂為中心；即使托盤朝它偏移，近端邊緣仍在托盤外 5 mm                                                                                                                | static                                |
| 麻將   | `assets/objects/mahjong/red_zhong.usdc`，放在墊子中央，字樣從手臂方向看是正的                                                                                                    | 剛體，box collider（見下文）          |
| 托盤   | 手臂底座前方 12 cm，以手臂為中心，和燈箱對正，凹槽長軸沿 x；variant set `tray` 決定凹槽形狀                                                                                      | static（見下文）                      |
| 牌架   | 只出現在 `scene_rack_one.usda`、`scene_rack.usda`、`scene_pick.usda` 和 `scene_sequence.usda`：以手臂為中心，凹槽沿 y，背面距墊子近端邊緣 5 mm，離 `shoulder_pan` 9.4 到 12.2 cm | static                                |

手臂的位置是從它 base link 的 bounding box 算出來的，所以底板會貼在燈箱底板上，而不是陷進去 2.4 mm。

手臂是 [`assets/robots/so_follower`](../../robots/so_follower/README_zh_hant.md)：這裡用來代表實體 SO-100 的 SO-101 模型，用 The Robot Studio 為 Vinmooog webcam 設計的腕部支架取代 Menagerie 的相機支架，並用 LeRobot 驅動下的 STS3215 伺服馬達參數取代 Menagerie 偏硬的參數。下面的 scripted policy 是在 Menagerie 的支架和伺服參數上調好的。換成 webcam、STS3215 伺服馬達並加上 `ServoFeedforward` 之後，pick-and-place 和立牌的結果如下文。在 seed 0 下用 `scripts/newton/benchmark_newton_tasks.sh` 各跑 100 個 episode：兩種托盤、立牌，以及只放紅中的牌架（`--task rack_one`）都是 100 個全部成功，紅中、青發都放進牌架則是 99 個成功。兩張牌的手牌在 5 個 episode 的檢查中只有 1 個成功，間隙 3.5 到 4.3 mm，超過 3 mm 的上限。下文中兩張牌的手牌、牌架和從多張牌中挑選的其他結果，都是在偏硬的伺服參數下量的。

## 材質與室內光

板子是白色硬質聚丙烯：在 `UsdPreviewSurface` 中，diffuse 約 `#F0F0ED`，roughness 0.4，IOR 1.49。顏色和 roughness 是估計值，不是量測值；1.49 是 PP 常見的折射率。

`scene.usda` 用 `/Scene/RoomLight` 照亮房間，這是一個均勻的 `DomeLight`，用來代替天花板燈。目前還沒有實測，所以採用一般室內的數值：水平面 500 lux（159 nits，因為 L nits 的均勻 dome 會產生 pi \* L lux），色溫 4000 K。`customData["room_light"]` 存放假設的 randomization 範圍：300 到 1000 lux、2700 到 6500 K。

手臂本身的十一個列印件就是 Bambu Lab PLA Basic Gold（10401），`#E4BD68`，STS3215 伺服馬達和黑色 PLA 的 webcam 支架是黑色；見 [`assets/robots/so_follower`](../../robots/so_follower/README_zh_hant.md)。要用其他 PLA 顏色，執行 `uv run scripts/lightbox/fetch_bambu_pla_colors.py`；它會把色表寫到 `assets/filament/`，並列入 gitignore，因為色表來源隨附於 AGPL-3.0 授權的 Bambu Studio。

## 燈管

一支 Ulanzi UA20 air tube（L110），裝在頂板底面的中線上。90 cm 的燈管橫跨頂板；扣掉兩側 5 mm 的側板，模型長 89 cm。圓柱的上半部（`Housing`）是黑色，下半部（`Diffuser`）是白色。照明由一個和擴散罩同尺寸、位於它正下方、朝下的 `RectLight` 負責，因為 RectLight 只從單面發光。它的強度依 UsdLux 規格以 nits 為單位。

| 規格     | 數值                      | 來源                                          |
| -------- | ------------------------- | --------------------------------------------- |
| 長度     | 90 cm                     | 使用者；Ulanzi 把 UA20 標為 3 ft              |
| 直徑     | 約 9 cm                   | 從 Ulanzi 的產品照估計                        |
| 照度     | 0.5 m 處 2820 lux，6500 K | 使用者                                        |
| 色溫     | 2700 到 6500 K            | 使用者與 Ulanzi 商品頁                        |
| 調光     | 1 到 100 %                | 只有 UA12 的經銷商頁面有寫；UA20 未確認       |
| CRI      | 95                        | 經銷商頁面                                    |
| 功率     | 20 W                      | Ulanzi 商品頁                                 |
| USD 強度 | 12796 nits                | 讓 90 × 9 cm 的發光面在 0.5 m 處達到 2820 lux |
| USD 色溫 | 6500 K                    | 預設值；額定設定，也是最接近 D65 的設定       |

這些規格以 `customData["ulanzi_tube"]`（`cct_range_k`、`dimming_range` 等）存在燈光 prim 上，供 domain randomization 使用。把 `inputs:intensity` 乘上調光比例，並在色溫範圍內設定 `inputs:colorTemperature`；其他色溫下的輸出沒有公開資料。

## 放置托盤

`scripts/lightbox/build_trays.py` 產生兩個托盤，用來訓練精確放牌。兩者都在直壁、沒有導引倒角的凹槽裡容納一張平放、牌面朝上的牌，所以偏離目標放下的牌會卡在邊緣上，高出約 4 到 8 mm，而不會滑進去：成功與否反映的是 policy 放手的位置。

| 變體                 | 凹槽                | 單側間隙                   | 外尺寸          | 質量（100 % 填充） |
| -------------------- | ------------------- | -------------------------- | --------------- | ------------------ |
| `rect_5x3mm`（預設） | 39 × 28 mm，深 8 mm | 沿牌長方向 5 mm，橫向 3 mm | 55 × 48 × 11 mm | 24 g               |
| `round_5mm`          | Ø46.4 mm，深 8 mm   | 比牌的對角線多 5 mm        | Ø62.4 × 11 mm   | 25 g               |

- 牌形凹槽寬 28 mm，比牌的 29 mm 長度還窄，所以轉了 90 度的牌放不進去；yaw 被限制在約 13 度以內。圓形凹槽只限制位置。
- 牌形托盤在長邊牆的中間有 14 mm 的手指讓位槽，給橫跨牌 22 mm 寬度夾持的 gripper 使用。讓位槽停在凹槽底面上方 4 mm，所以指尖至少要在牌底往上 4 mm 處，而轉了角度的牌，其角會落在這個台階上並傾斜，而不是落到底面。圓形凹槽在牌的長邊旁本來就留有空間。
- 兩者凹槽周圍都有 8 mm 的邊框（牌形托盤在手指讓位槽後方為 4 mm），外側頂緣有 1 mm 倒角，凹槽邊緣有 0.4 mm 的去角，小到不會導引牌，底部有四個 Ø8 × 1 mm 的凹槽用來貼矽膠腳墊。
- 用 Bambu Lab PLA Basic Black（10101）平放列印，100 % 填充以增加重量；不需要支撐。算圖採用 sRGB `#262626` 加一點光澤作為估計值，因為 Bambu 的 `#000000` 色票沒有實際的 albedo。
- 這裡和牌架、腕部相機支架的質量，都採用 PLA Basic 的密度 1.24 g/cm³（ISO 1183）。來源：[Bambu Filament Technical Data Sheet V3.0, PLA Basic](https://cdn.shopify.com/s/files/1/0584/7236/6216/files/Bambu_PLA_Basic_Technical_Data_Sheet_bf3411ce-be39-4db7-9669-1b4671d2196b.pdf?v=1734060943)，可靠度第 2 級，廠商公布；限制：這是材料的典型值，印件有空隙，即使 100 % 填充也會略輕。

**成功判定。** `src/env/lightbox/newton/scene.py` 裡的 `tile_seated()` 從托盤的 `customData["tile_tray"]` 讀取規格：牌底的四個角都在凹槽輪廓內，牌中心離放好時的高度在 1 mm 以內，牌的傾斜在 5 度以內。headless 檢查會把牌從每個托盤邊緣上方 3 mm 處放下：

| 放下方式                         | `rect_5x3mm`            | `round_5mm` |
| -------------------------------- | ----------------------- | ----------- |
| 置中、偏移 0.8 倍間隙、yaw 10 度 | 放好                    | 放好        |
| 橫向偏移 20 mm                   | 卡在邊緣，+8 mm         | 翻倒        |
| yaw 35 或 90 度                  | 卡在台階或邊緣上，+6 mm | 放好        |

**擺放位置與 randomization。** gripper 朝下、在桌面高度時，SO-101 能觸及的範圍是離底座約 0.07 m 到 0.30 至 0.34 m（用 MuJoCo 對 Menagerie 模型取樣得到）。托盤放在手臂和墊子之間，離底座 0.12 m；墊子中央的牌約在 0.27 m 處；墊子遠側的一半超出觸及範圍。`/Scene/Tray` 上的 `customData["tray_randomization"]` 存放範圍：x 在預設值 1 cm 以內，y 從 -0.08 到 0.08 m，不旋轉。墊子的位置是依最長的托盤變體和 x 範圍決定的，所以任何取樣都不會和它重疊。觸及範圍的檢查只看運動學，忽略碰撞。

**托盤是 static 的。** 托盤是 static 的道具，不是剛體。如果是有這麼多 collider 的剛體，image 裡 USD 25.05 的 `UsdPhysics.LoadUsdPhysicsFromRange`（Newton 的 `add_usd` 會呼叫它）會不定時 segfault，即使是只有一個剛體加十二個 cube collider 的最小檔案也一樣。列印出來的托盤約 25 g，放在橡膠腳墊上，所以把它固定住是合理的近似；要做 randomization 就移動它的 transform。

**設計考量。** 上面的數字並不是一次就到位；以下說明它們為什麼最後是這樣。

- _兩種形狀，而不是一種。_ 牌形凹槽同時限制位置和 yaw；圓形凹槽只限制位置，因為牌在裡面可以是任何角度。分開來能得到兩個獨立的精確度訊號，而不是混在一起的一個成功或失敗。放兩種凹槽的單一托盤被否決了：不是目標的那個凹槽會出現在畫面裡，成為沒有任務意義的干擾物。
- _沒有導引倒角。_ 這個任務要量的是 policy 在哪裡放開牌，而不是讓托盤幫它修正差一點的放置。有倒角的開口會讓偏離目標的牌滑進凹槽，被判成它不配得到的成功。直壁則讓失誤看得出來：牌會卡在邊緣，抬高而且通常是傾斜的，`tile_seated()` 的高度和傾斜檢查都會抓到。
- _5 mm 間隙從哪裡來。_ 它針對的是 SO-101 開迴路放置的誤差，而不是列印公差。單顆 STS3215 伺服馬達的背隙在無負載時量到 0.62 度、有負載時 1.30 度，在 100 mm 的力臂上是 1.1 到 2.3 mm。來源：[An open-source test stand for backlash measurement in low-cost UART servo motors](https://pmc.ncbi.nlm.nih.gov/articles/PMC13087586/)，可靠度第 1 級，同儕審查；限制：這是單顆伺服馬達的測試台，不是組裝好的手臂。另一份拆解測試量到 0.87 度的背隙，以及在 100 mm 處約 ±0.3 mm 的同方向重複精度。來源：[Testing of Feetech STS3215 Servomotor](https://robonine.com/testing-of-feetech-sts3215-servomotor-backlash-repeatability-and-torque/)，可靠度第 3 級，和廠商有關聯的拆解測試；限制：只測一顆，沒有說明樣本數。把移動 gripper 的四個關節以平方和開根號合併，再換算到托盤約 0.30 m 的距離，無負載的數字約 5 mm，有負載的約 11 mm。5 mm 落在低標：這是訓練良好的閉迴路 policy 應該穩定達成的目標，而不是為了讓每次嘗試都成功而放寬的餘量。下一個自然的難度是 2.5 mm 的變體；間隙是 `scripts/lightbox/build_trays.py` 裡的參數，沒有寫死在 mesh 程式碼裡。
- _為什麼長方形凹槽的間隙不對稱（5 x 3 mm，而不是 5 x 5）。_ 第一版兩個軸都用 5 mm，凹槽是 39 x 32 mm，看起來沒有限制。在模擬器裡做 yaw 掃描（以 0 到 90 度放下牌，記錄它停在哪裡），結果顯示 90 度的牌還是放得進去：牌的 29 mm 長度比 32 mm 的凹槽短，所以牌形的重點（限制方向）在最大的失誤上悄悄失效了。把橫向間隙縮到 3 mm，凹槽寬度變成 28 mm，比牌的長度窄，90 度的牌在物理上就無法掉到邊緣以下。沿牌長方向的間隙維持 5 mm；只有讓方向漏掉的那個軸需要收緊。
- _為什麼手指讓位槽停在底面上方 4 mm，而不是挖到底。_ 第一版挖到全深。以 30 到 45 度 yaw 放下的牌，其角可能卡進加寬的讓位槽開口，停在接近放好的高度，只看高度的檢查會把它判成成功，即使明顯傾斜。讓位槽停在 4 mm 高處就留下一個台階：轉了角度的牌，其角現在會落在台階上而被抬高，高度檢查就能抓到。代價是放牌時指尖至少要在牌底往上 4 mm 處。
- _為什麼邊框最後是 8 mm。_ 下限來自手指讓位槽，它後面需要留 4 mm 的牆；上限則是要讓托盤明顯比牌重，這樣橡膠腳墊抓住之前，gripper 的意外接觸也推不動它。8 mm 兩者都滿足，又不會像更早一版較寬的邊框那樣，在牌旁邊顯得太過笨重。這是以暫定的 14 g 牌重判斷的；牌改成實測的 20 g 後，24.5 g 和 23.7 g 的托盤只剩牌重的約 1.2 倍，托盤任務還沒有用新牌重重跑。

## 麻將牌架

`scripts/lightbox/build_rack.py` 產生一個讓牌排成一列立著的牌架，字樣朝向手臂，就像手牌一樣：一條有低矮前緣的凹槽、一面後牆、一個朝後牆往下傾斜的底面，以及位於手臂左側的端擋。它參考市售大尺寸麻將牌用的牌架，也就是牌往後靠在牆上的 J 形槽，但每個尺寸都是依 SO-101 的 gripper 和觸及範圍設計，而不是依玩家的手指。

| 部位     | 尺寸                                                               |
| -------- | ------------------------------------------------------------------ |
| 外尺寸   | 28.9 × 141 × 14.8 mm，端擋高 22 mm；100 % 填充時 38 g              |
| 凹槽     | 底部寬 21 mm（牌的 17 mm 加上兩側各 2 mm），長 136 mm，可放 6 張牌 |
| 底面     | 朝後牆往下傾斜 10 度；最低處厚 3 mm                                |
| 前緣     | 高出底面 5 mm，頂部厚 3 mm                                         |
| 後牆     | 高出底面 12 mm，頂部厚 4 mm，楔形                                  |
| 導引倒角 | 1.5 mm、45 度，位於前緣和後牆的內側頂緣                            |
| 端擋     | 厚 5 mm，封住凹槽的 +y 端，也就是手臂的左側；右端開放              |
| 腳墊     | 底部有四個 Ø8 × 1 mm 的凹槽，用來貼矽膠腳墊                        |

牆面和傾斜的底面垂直，整個剖面是一次擠出成形，所以可以底面朝下平放列印，不需要支撐。和托盤一樣用 Bambu Lab PLA Basic Black（10101）列印。`/Rack` 上的 `customData["tile_rack"]` 以牌架座標系（原點在底面中心，+x 從前緣指向後牆，端擋在 +y）記錄凹槽的幾何：底面的前緣底端、斜度和法向量，以及端擋的面。和托盤一樣，牌架是帶 box collider 的 static 道具；底面和牆是繞 y 轉 10 度的 box，每個導引倒角則是再多轉 45 度、有一面貼著倒角的 box。它們的面和列印表面的差距在 0.1 mm 以內。

在模擬器裡把牌直立放下，牌的前下緣在底面上方 1 mm，位置從預定點前方 3.5 mm 到後方 3.5 mm 之間，牌每一次都會往後倒，最後以底面著地停住，傾斜 10.2 度，中心離放好的高度差 0.1 mm。

**設計考量。** 參考的是 MakerWorld 模型 2670954，一個大尺寸麻將牌架（來源：[MakerWorld](https://makerworld.com/zh/models/2670954-large-tile-mahjong-rack)，可靠度第 4 級，社群模型頁面；限制：只看了它的照片和自動翻譯的說明，它的檔案採 MakerWorld 的 Standard Digital File License，所以沒有下載或複製任何檔案）。照片顯示一個底面、一道矮的前緣和一面往後傾、較高的後牆；其餘都是從手臂的條件推導出來的。

- _用凹槽，而不是單純的 L 形。_ L 形只有底面和後牆、沒有前緣，牌必須滑到角落才會定位。這需要底面比摩擦角還陡，以牌的摩擦係數 0.5 來說約 27 度，會讓牌躺下一半。在 10 度時，放在角落稍前方的牌就會停在那裡，而沿著這一排滑動的牌也沒有東西擋住它往手臂方向跑。前緣和後牆把牌底的橫向位置限制在 ±2 mm，導引倒角則把凹槽能接住的範圍擴大到約 ±3.5 mm。
- _為什麼底面要傾斜。_ 在平的凹槽裡，直立的牌會往前緣或後牆搖，看它剛好往哪邊倒，所以停下來的姿勢不可重複。傾斜 10 度後，每張直立放下的牌都會往後倒到底面著地，最後姿勢都一樣，也讓字樣稍微朝上對著相機。斜度再大，牌倒下時頂端會往後移得更多（10 度時 5 mm），撞到後面的夾爪。
- _比牌矮。_ gripper 夾住牌 29 mm 中的頂部 7 mm，指尖再往下伸 7 mm，也就是在底面上方 14 到 15 mm 處。後牆高 12 mm、前緣高 5 mm，所以牌放到底時手指都碰不到它們，而牌架裡的牌也能用同樣方式再夾起來。
- _整體要低。_ 在底座附近，從上往下的觸及範圍會隨高度減少。手指朝下的 IK 探測顯示，在離 `shoulder_pan` 軸 9 到 12 cm 處（也就是牌架的位置），夾取點最高只能到桌面上方 50 到 70 mm；越過牆把牌帶進去約需 45 mm。所以底面 3 mm、整體 14.8 mm：如果牌架墊高，觸及範圍就不夠了。
- _端擋與它的高度。_ 牌一張接一張往左滑，靠到端擋時對齊。第一版把它做得和牆一樣高，14.8 mm，讓從側面夾牌的夾爪能越過它；下面會說明為什麼放棄那種夾法。改成手指夾在牌的正面和背面後，就沒有東西需要越過端擋，所以它現在高 22 mm，遠高於從中間被推的牌可能翻過去的高度。右端維持開放。
- _為什麼 policy 是滑動牌，而不是推整排。_ 第一版 policy 從牌 22 mm 的兩側夾，兩張都放進去後，用閉合夾爪的外側面低低地在凹槽裡把整排往左推。三排沒有一排推到位：MuJoCo 把每個夾爪當作它的 convex hull 處理碰撞，而夾爪往上約有 20 度的外擴，所以推力落在牌的頂緣，讓牌轉了約 20 度，並把第一張的頂部推過當時 14.8 mm 的端擋；它們又彈回去，彼此相隔 2 到 3 mm。從側面夾的話，夾爪也必須卡在牌和旁邊的牌之間。改成夾正面和背面後，手指都在牌的寬度內，所以每張牌都能先放在它的位置旁邊，再面對面往左滑，直到碰到端擋或前一張牌。
- _六張牌，而不是完整的手牌。_ 台灣麻將的 16 張手牌長 35 cm，超出手臂從一個底座位置由上往下能觸及的範圍。凹槽長度由 `scripts/lightbox/build_rack.py` 裡的 `SLOTS` 決定。
- _間隙與導引倒角。_ 托盤刻意不加導引倒角，以量測 policy 放手的位置。牌架則是用來組手牌的治具，所以反過來要容忍差一點的放置：每側 2 mm 加上 1.5 mm 的導引倒角。

## 相機

`scene.usda` 有兩台相機，都和 [workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop) 的任務環境（commit `ce807d9` 的 `task_env_cfg.py`）一樣是 640 × 480：手臂的腕部 webcam，以及放在 workshop 外部相機位置的一台 Logitech C920。它們的參數記錄在 `customData["camera"]`。

| 相機          | Prim                                     | 位置                                                                                              | 水平視角       |
| ------------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------- | -------------- |
| `gripper_cam` | 手臂的 `camera_mount/webcam/optics` 底下 | webcam 的鏡頭，在 `gripper` link 座標系中的 (-0.005, 0.068, -0.026) m，偏離其軸線 36.1 度朝向夾爪 | 41.25 度，實測 |
| `side_cam`    | `/Scene/side_cam`                        | 一台 C920 裝在墊子左緣旁的直立支架上，鏡頭在桌面上方 0.30 m，往下看 54 度                         | 54.6 度，實測  |

- **腕部相機。** Vinmooog webcam，上下顛倒安裝，所以夾爪出現在畫面下方；實機畫面在軟體裡轉 180 度來配合。焦距 3.6 mm 是商品頁的數值；aperture 依 2026-10-03 在 640 × 480 下[校正](../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正)出的視角設定，相當於焦距 850 px。實體鏡頭的畸變和主點 (373, 214) 沒有模擬。見 [`assets/robots/so_follower`](../../robots/so_follower/README_zh_hant.md)。
- **側面相機。** 一台 Logitech C920。Logitech 標示的焦距為 3.67 mm，1080p 時視角為 70.42 x 43.3 度（來源：[C920 Technical Specifications](https://support.logi.com/hc/en-us/articles/360023307294-C920-Technical-Specifications)，可靠度第 2 級，廠商發布；限制：只有 1080p 的數值）。2026-10-03 在 640 × 480 下[校正](../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正)實體相機，焦距 620 px，垂直 42.36 度、水平 54.6 度，比最初依 1080p 數值假設的垂直 43.3 度窄；這個值記在 `scripts/lightbox/build_lightbox.py` 的 `C920_VERTICAL_FOV_DEG`。實體鏡頭的畸變（畫面邊緣最多約 6 px）和主點 (329, 245) 沒有模擬。
- **側面相機的位置。** 擁有者的 C920 裝在燈箱底板上的直立支架上，鏡頭離底板不超過 35 cm；其餘是在這裡選定的，不是實測。它立在墊子左緣旁，在 `shoulder_pan` 軸前方 0.22 m、左方 0.24 m，鏡頭離底板 30 cm，瞄準該軸前方 0.22 m、左方 2 cm 的桌面，往下 54 度。這是在高度 30 到 35 cm、墊子左側各位置之間搜尋，並讓墊子、托盤和牌架都至少在畫面內 30 px 的條件下，能達到的最近位置。墊子上的一張牌約佔 46 px；在最初的位置（手臂左方 0.39 m，鏡頭高 35 cm）只有 31 px，渲染出來的七、八、九筒、索、萬只分得出花色，幾乎分不出點數。從現在的位置點數也看得出來。牌架裡的牌面向手臂，所以從側面只看得到邊緣；請用腕部相機辨識。手臂大部分在畫面外。位置和瞄準點都是相對於 `shoulder_pan` 軸與桌面交點的偏移量，記錄在 `SIDE_CAMERA`。
- **側面相機的機身。** `c920.usda` 由 `scripts/lightbox/build_c920.py` 繪製，依據 Logitech 標示的 94 × 29 × 24 mm，其餘則參考 Logitech 的正面產品照並縮放到該寬度：兩端各一個 18 mm 的霧面方塊（實機是點狀格柵），內側邊緣各有一條藍色條紋；中間是有光澤的部分，正面面板 51 × 22 mm；鏡頭由階梯狀的圓環組成；夾子像裝在腳架上時一樣折到機身下方，腳架螺孔在它底面的中央（`customData["webcam"]["tripod_mount_m"]`）。沒有文字、格柵孔或線材。一個由三個灰色方塊組成的示意支架撐著它：底板上一塊 70 mm 見方、6 mm 厚的底座，離墊子 8.8 cm；一根 15 mm 見方的立柱；以及在腳架螺孔處、夾子下方的一個 20 mm 方塊。支架以及包住相機（含夾子）的一個 box 會參與碰撞。四個 scripted policy 的 headless 執行（各 20 個 episode，seed 0）全部成功，也沒有任何接觸碰到相機或支架；用同樣方式記錄到的牌與墊子之間的接觸，證明這項檢查確實看得到接觸。
- **架設側面相機。** 在實體燈箱裡量測：從前方開口邊緣（手臂底板齊平的那個邊）、從左側內牆（從前方往裡看時手臂的左邊）以及從底板量起。手臂的 `shoulder_pan` 軸在燈箱的中線上，前緣後方 6.1 cm。`scripts/lightbox/build_lightbox.py` 會把這些數值寫到 `side_cam` 的 `customData["camera"]["placement_in_box"]`。

  | 項目             | 位置                                                   |
  | ---------------- | ------------------------------------------------------ |
  | 立柱中心         | 前緣後方 28.1 cm，距左側內牆 17.4 cm，垂直立起         |
  | 底座             | 70 mm 見方，以立柱為中心；邊緣和燈箱對正               |
  | 鏡頭中心         | 前緣後方 28.1 cm，距左側內牆 20.5 cm，底板上方 30.0 cm |
  | 朝向             | 正對燈箱橫向，朝右牆；相機正面和側牆平行               |
  | 俯角             | 從水平往下 53.7 度                                     |
  | Roll             | 無：相機長邊保持水平，和前緣平行                       |
  | 瞄準點（底板上） | 前緣後方 28.1 cm，距左側內牆 42.5 cm，中線左側 2 cm    |

  鏡頭比立柱離牆遠 3.1 cm，因為相機在夾子上往前傾。開啟相機檢查瞄準時，畫面中央應該落在前緣後方 28.1 cm、燈箱中線稍微偏左的地方。

- **Randomization。** 沿用 workshop 外部相機 ±2 cm（z 為 ±1 cm）和 ±0.05 rad 的姿勢擾動，記錄為 `position_jitter_m`、`rotation_jitter_rad`。`env.lightbox.isaaclab.scripted --randomize camera` 會在 Reach task 套用它們；C920 機身不會跟著相機動，所以往後移進機身的偏移會改成往前（見 [experiments/mahjong](../../../experiments/mahjong/v0_pipeline_zh_hant.md#domain-randomization選用reach-task)）。

`src/env/lightbox/newton/scene.py` 裡的 `Cameras` 用 Newton 的 ray-traced `SensorTiledCamera` 渲染彩色、深度和 shape index，用一個朝下的光源代替燈管，並開啟貼圖。兩台相機在兩個 CPU 核心上每幀約 0.2 秒。兩種 viewer 都會在 GUI 裡顯示彩色影像、在場景中顯示視錐，每個模擬秒更新兩次。

## Scripted pick-and-place policy

`src/env/lightbox/newton/pick_place.py` 把牌以隨機位置和 yaw 放到墊子上，再用 scripted policy 把它夾起來放進托盤。policy 從模擬器讀取牌和托盤的姿勢，輸出六個伺服馬達的目標位置，順序是 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll`、`gripper`。

1. 在關節空間移動到墊子上方的預備姿勢，同時張開 gripper。
2. 移到牌上方 4 cm，gripper 垂直朝下，夾爪在牌中心上方 5 mm 處橫跨牌 22 mm 的寬度，然後下降並閉合。
3. 抬起，並讀取牌在手中實際的位置。
4. 把牌帶到凹槽上方 2.5 cm，轉到讓牌的長邊和凹槽對齊，降到凹槽底面下方 1.5 mm，活動夾爪往手指凹槽張開約 7 mm，再退出。

IK 是在 solver 的 MuJoCo 模型上做 damped least squares。手臂的兩個限制影響了 script 的設計：

- 在牌的高度從上往下夾時，最遠只到離 `shoulder_pan` 軸 0.25 m，懸停越高越近，因為 `wrist_flex` 會碰到極限。所以牌只在墊子離該軸 0.24 m 以內的區域取樣，大約是墊子靠近手臂的一半。托盤離軸 8 到 12 cm，需要上臂往後仰，所以在它上方懸停的高度比較低。
- 在托盤上方時，腕部相機支架如果朝向底座，會撞到肩部外殼，所以 policy 會選讓它朝外的 gripper yaw。

手臂的伺服馬達是 LeRobot 以 P 16 驅動的 STS3215（見 `assets/robots/so_follower/README_zh_hant.md` 的「伺服馬達」）：只有比例控制，kp 18.2 N m/rad，所以會停在目標前方，差距是負載除以 kp，碰到接觸時也會退讓。每個 scripted policy 都先規劃想要的關節位置，再送出經 `ServoFeedforward`（`scene.py`）補償的目標，也就是加上模型的重力扭矩和反電動勢 damping 再除以 kp，實體手臂上也能這樣做。剩下的是摩擦（每個關節最多約 0.6 度）和接觸，放牌的動作是針對這兩者設計的：

- 托盤的手指凹槽在凹槽底面上方 4 mm 處有一道 ledge，所以指尖夾牌的位置必須高於這個高度。最初的寫法在牌中心夾取，指尖只在牌底上方 2.4 mm：夾爪會先落在 ledge 上，牌懸在底面上方 1.4 mm。之前偏硬的伺服馬達則是硬把它壓了下去。
- 放牌時瞄準底面下方 1.5 mm，不論摩擦讓伺服馬達停在哪一側，都會把牌壓到底面上。
- 夾爪只張開 3 mm 時，會拖動在凹槽間隙內轉動的牌，牌卡在兩個指尖之間，加上手臂柔軟會退讓，6 個 episode 中有 5 個把牌帶出托盤。張開 7 mm（gripper 目標 0.12 和 0.14 rad 都是 6 個全部成功，採用 0.13）時，指尖就能離開牌。超過約 0.15 rad，活動夾爪會碰到手指凹槽的後牆。

`--headless` 會跑 20 個 episode，托盤姿勢也從 `tray_randomization` 取樣，並確認成功率達 90 %：

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.pick_place --headless
```

用 seed 0（20 個 episode）和 1（50 個）時，在 `rect_5x3mm` 上 70 個全部放好；用 seed 2 時，在 `round_5mm`（`--tray round_5mm`）上 20 個全部放好，每個 episode 的模擬時間是 7.3 到 9.2 秒。牌最後沿凹槽方向離中心 1.9 mm 以內、橫向 2.9 mm 以內：活動夾爪張開時，牌會跟著它往側邊移，3 mm 的間隙吸收了這段位移。viewer 模式會在 `scene.usda` 預設的托盤位置上重複播放 episode。

## 把牌立起來

`scene_stand.usda` 拿掉了托盤；它 layer 的 `customLayerData["tile_stand"]` 記錄了任務：把牌以短邊立起來，字樣正立並面向手臂，位置在墊子中線上、離 `shoulder_pan` 軸 21 cm，比墊子中心近 2.2 cm。`src/env/lightbox/newton/stand_tile.py` 和 pick-and-place 一樣，把牌牌面朝上以隨機位置和 yaw 放到墊子可觸及的區域，再用 scripted policy 把它立起來。`tile_standing()` 判定牌已立起的條件是：字樣的上方向和垂直方向相差 10 度以內，牌面朝向 `shoulder_pan` 軸的偏差在 20 度以內，中心離目標 2 cm 以內、離立起時的高度 2 mm 以內。

1. 從上往下橫跨牌的寬度夾取，夾取點從中心往字樣頂端偏 7 mm，夾爪沿牌的 +x 方向閉合，讓 gripper 裝相機支架的那一側最後朝上。
2. 平拿著牌，以手臂能到達的高度（最高到墊子上方 9 cm）移動，在目標處放下，字樣頂端朝離開手臂的方向。
3. 以靠近手臂的底邊為支點（這條邊一直貼在墊子上）把牌翻起來，直到它往遠離手臂的方向傾斜 20 度。如果牌在夾爪裡轉動、傾斜超過 24 度，就再把差的角度翻過去。
4. 慢慢把夾爪張開約 3 mm，讓 gripper 往側邊離開牌 5 mm，然後等待；牌會搖回去以短邊立住。上升，轉到零點姿勢，再回到初始姿勢。

為什麼這樣做：

- 手指保持水平時，手臂無法靠近墊子 10 cm 以內：`wrist_flex` 會碰到極限。在目標位置，翻牌最多只能解到傾斜 20 度；而以短邊立著的牌要超過約 30 度才會倒，所以 20 度時放手，它會搖回直立。
- 夾爪只在尖端附近夾住牌。在空中翻轉時，牌往下滑了約 7 mm 脫出夾爪，有時還會掉落；在墊子上翻起時，牌的重量則落在它的邊上。
- 平放時，牌比它立起來的位置往外多伸 3 cm。在墊子中心，這會超出手臂由上往下的觸及範圍，所以目標比中心近手臂 2.2 cm。
- 只有五個關節，gripper 的軸線一直在手臂的平面內，而這個平面在 `shoulder_pan` 軸側邊 1.8 cm 處，所以只能瞄準字樣的上方向；牌面朝向則由這個平面決定，和手臂方向相差幾度以內。
- 放開牌時，`elbow_flex` 接近 85 度的極限。從那裡往手臂方向退出會超過極限；停在極限時，20 回合中有 5 回合夾爪把牌撞倒，所以 gripper 只往上離開牌。從那裡直接轉到預備姿勢，手指會往下掃過立著的牌；轉向零點姿勢時，手指則是往外、往上越過它。

當牌的 +x 朝回手臂時，手腕的 roll 不夠大，無法用那種方式夾取。這時 policy 會從另一個方向夾起牌，依序嘗試轉 90、-90、135、-135、45 或 -45 度，取第一個能讓夾取進入觸及範圍的角度，把牌放回去後再重新夾取。夾取狀態會在抬起後、放平後和翻起後各檢查一次；如果發現牌脫出夾爪，就在它所在的位置重新夾起。

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.stand_tile --headless
```

用 seed 0（20 個 episode）和 1（50 個）時，70 個全部成功立起，牌面朝向和手臂的偏差在 7.7 度以內，中心離目標在 5.2 mm 以內，中位數分別是 3.7 和 3.2 mm；有 12 個 episode 需要先轉向。換成 STS3215 伺服馬達並加上 `ServoFeedforward` 之後，script 不需要修改。每個 episode 都建立自己的模擬，所以同一個 seed 會重現相同結果。

## 兩張牌的手牌

`scene_hand.usda` 是 `scene_stand.usda` 再加上一張青發（`assets/objects/mahjong/tiles/dragon_green.usda`），位於 `/Scene/Mahjong2`。它的 `customLayerData["tile_hand"]` 記錄了任務：把兩張牌以立牌目標為中心立成一排，就像手牌一樣，字樣正立並面向手臂，從手臂的左邊起依 `order` 排列：紅中、青發。`src/env/lightbox/newton/hand.py` 裡的 `tiles_in_hand()` 判定這一排成立的條件是：兩張牌都如上述立起，兩張牌側面之間的間隙最多 3 mm，兩者中心在朝手臂方向上最多相差 4 mm，牌面朝向彼此相差最多 10 度，而且這一排的中心離目標在 2 cm 以內。

每個 episode 都把兩張牌牌面朝上隨機放下，彼此至少相距 4.5 cm，並且在這一排周圍 12 cm 深、14 cm 寬的範圍之外：張開的夾爪會往側邊伸出約 4 cm，在離這一排更近的地方夾牌，曾經撞倒已經立好的牌。

1. 和單張牌的任務一樣，把青發立在這一排的右半邊。
2. 回到這一排上方的預備姿勢，再把紅中立在青發實際位置左側 15 mm 處。夾爪夾住的是牌朝向相鄰牌的兩側，所以無法直接放到緊貼著它的位置；放手後 gripper 會往固定夾爪那一側（也就是左邊）移開。
3. 閉合夾爪，用固定夾爪的外側面在墊子上方 6 mm 處把紅中往右推，讓它滑動而不是翻倒，直到它停在青發左側 0.5 mm、和青發對齊。

在兩張牌之間以及推之前，手臂都以關節空間移動回到預備姿勢。如果直接移過去，gripper 轉回朝下時會掃得很低，把平放的牌推走。直角座標移動也會拒絕超過 0.3 rad 的 IK 步長（這表示 IK 跳到了手臂的另一個解），較小的步長則限制在每個控制步 0.1 rad。

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.hand --headless
```

用 seed 0 時 20 個 episode 全部組好手牌，用 seed 1 時 30 個成功 28 個。在這 48 個成功的 episode 裡，間隙為 1.1 到 2.5 mm，中心在朝手臂方向上最多相差 3.2 mm，牌面朝向彼此相差 1.5 度以內。兩次失敗分別是：青發從夾爪掉出，落下時半倒，重新夾起時的姿勢手臂無法搬運；以及紅中在轉向後倒下。

## 放進牌架的手牌

`scene_rack.usda` 是 `scene_hand.usda` 再加上位於 `/Scene/Rack` 的牌架。它的 `customLayerData["tile_rack"]` 記錄了任務：兩張牌都放進牌架的凹槽，字樣面向手臂，從手臂的左邊起依 `order` 排列，先紅中再青發，第一張靠著端擋，下一張靠著第一張。`src/env/lightbox/newton/rack.py` 裡的 `tiles_in_rack()` 判定一張牌到位的條件是：傾斜角和底面的 10 度相差 4 度以內，牌面和牌架正對的偏差最多 10 度，中心離靠在底面上的高度在 1.5 mm 以內，而且牌底在兩面牆之間；判定這一排成立的條件是：以牌的中心量測，端擋和每張牌與下一張的距離都最多 2 mm。牌的放法和兩張牌的手牌相同。

依 `order` 對每張牌：

1. 和單張牌的任務一樣，在立牌目標處把它立起來。如果手臂回到預備姿勢時它已經倒了，就再立一次。
2. 從上往下夾住牌正面和背面的頂部 7 mm，固定夾爪在字樣前方 1 mm，抬起後轉到和牌架正對。
3. 把牌直立放進凹槽，位置在它的定位點右側 4 mm、底面上方 1 mm，然後以 1 cm/s 往左滑，直到碰到端擋或前一張牌（以牌的姿勢判斷）。
4. 慢慢張開夾爪；在牌後方的活動夾爪往後退，牌跟著它往後倒到底面上。上升並回到預備姿勢。

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.rack --headless
```

用 seed 0 時 20 個 episode 全部組好手牌，用 seed 1 時 30 個也全部成功，花費 40 到 62 個模擬秒。在全部 50 個 episode 裡，間隙為 0.1 到 0.4 mm，牌面和正對方向相差 0.2 度以內，傾斜角和底面相差 0.2 度以內；每張牌往後倒時都會滑到後牆上靠著。有一個 episode 的紅中在立起後倒下，又被重新立起。

## 從多張牌中挑選

`scene_pick.usda` 和 `scene_sequence.usda` 是牌架任務的變形，墊子上的牌比要放進牌架的多：牌架，以及 `/Scene/Tiles` 底下來自 `assets/objects/mahjong/tiles` 的一萬、二萬、三萬、二筒和二索。干擾牌和目標牌有相同的花色或點數，所以要分辨它們必須兩者都讀。它們的 `customLayerData["tile_pick"]` 和 `["tile_sequence"]` 是 `tile_rack` 再加上 `tiles`（墊子上的每一張牌），而 `order` 只列出要放進牌架的牌，從手臂的左邊起：

| 場景                  | `order`          | 留在墊子上             |
| --------------------- | ---------------- | ---------------------- |
| `scene_pick.usda`     | 二萬             | 一萬、三萬、二筒、二索 |
| `scene_sequence.usda` | 一萬、二萬、三萬 | 二筒、二索             |

用 `python -m env.lightbox.newton.rack --task pick` 或 `--task sequence` 執行。每個 episode 都像兩張牌的手牌那樣放下全部五張牌，彼此至少相距 4.5 cm，並避開立牌目標；scripted policy 和牌架任務的相同，只是只交給它 `order` 裡的牌，因為它讀的是模擬器的姿勢，而不是字樣。當 `order` 裡的牌都滿足 `tiles_in_rack()`，而且沒有其他牌的中心停在凹槽上方時，episode 才算成功。

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.rack --task sequence --headless
```

| 任務       | Seed 0（20） | Seed 1（30） | 模擬時間   | 間隙          |
| ---------- | ------------ | ------------ | ---------- | ------------- |
| `pick`     | 19           | 30           | 21 到 29 s | 0.2 到 0.3 mm |
| `sequence` | 18           | 28           | 60 到 83 s | 0.0 到 0.7 mm |

留在墊子上的牌沒有一張被撞進牌架。四次失敗全都出在立牌，而不是其他牌造成的：

- 有三次，立好牌後退出時 gripper 還留在牌上，回到預備姿勢的移動就把牌拖倒了：兩個任務在 seed 0 的第 6 個 episode 裡，二萬都是牌面朝下倒下，立牌動作無法再把它夾起；`sequence` 在 seed 0 第 15 個和 seed 1 第 9 個 episode 裡，牌則被抬到觸及範圍之外。
- 有一次，在 `sequence` seed 1 的第 24 個 episode，從第三張牌退出時手臂往後擺，gripper 移動 4 cm 的同時 `shoulder_lift` 從 19 度轉到 -100 度，手指把已經在第二格的二萬往前撞到前緣上。手腕在極限時，退出動作只固定夾爪的軸線，pitch 是自由的；在牌架任務裡，立牌時第二格從來不會有牌。

## 模擬器注意事項

- 把 `scene.usda` 載入 Newton 時，要先呼叫 `SolverMuJoCo.register_custom_attributes(builder)`，並帶上 `schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()]`。少了它們，手臂的 `MjcActuator` prim 會被丟掉，手臂會垮下來。
- `/Scene/PhysicsScene` 設定了 MuJoCo 的 elliptic friction cone 和 `impratio` 10，從 `so101.usda` 自己的 physics scene 複製而來，場景並沒有引用那個 physics scene。如果用預設的 pyramidal cone 和 `impratio` 1，夾住的牌在一秒內就會從 gripper 滑出去。
- 在 Newton 的 MuJoCo solver 下，牌的圓角 convex-hull collider 會穿過 box collider 往下沉，XPBD 則撐得住。所以 `scene.usda` 把牌的碰撞近似設為 `boundingCube`，誤差在牌 1 mm 的圓角半徑以內。板子和墊子的 collider 也是 `boundingCube`，對它們來說是精確的。
- 牌和它接觸的表面之間的摩擦。Newton 的 MuJoCo 對兩個 geom 取 `priority` 較高那一個的摩擦；`priority` 相同時取兩者中較大的值。PhysX 則把兩個材質取平均，除非某個材質指定了別的合併模式。

  | 牌對           | Newton（MuJoCo），滑動 | PhysX，靜 / 動 | 來源                                                                                                                                                                                                                                                                 |
  | -------------- | ---------------------- | -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | 夾爪           | 0.2                    | 0.25 / 0.2     | 3D 列印 PLA 的乾摩擦文獻值，見[夾爪摩擦](../../robots/so_follower/README_zh_hant.md#夾爪摩擦)                                                                                                                                                                        |
  | 托盤、牌架     | 0.2                    | 0.25 / 0.2     | 同一組係數，`scripts/lightbox/build_trays.py` 的 `PLA_FRICTION`；`bind_pla_physics` 把這個材質綁到每個托盤和牌架的碰撞形狀上，並和夾爪一樣設 MuJoCo `priority` 1、PhysX 的 `min` 合併模式。不這樣設的話，會由牌自己較大的摩擦勝出                                    |
  | 另一張牌       | 0.4                    | 0.5 / 0.4      | 牌自己的暫定值（`assets/objects/mahjong`）                                                                                                                                                                                                                           |
  | 泡棉墊、燈箱板 | 1.0                    | 0.5 / 0.45     | 沒有來源：泡棉墊和燈箱都沒有物理材質，Newton 用 `ShapeConfig` 的預設值 1.0，Isaac Lab 用預設材質 0.5 / 0.5，再和牌的值合併。PhysX 欄是依這些預設值推得的，PhysX 沒有實際跑過。沒有合適的文獻值：EVA 泡棉的摩擦隨孔隙率和負載變化很大，找到的資料也都不是對塑膠牌量的 |

  泡棉墊是唯一還停在模擬器預設值的接觸，兩個模擬器的值也不一致。用 [`experiments/friction`](../../../experiments/friction/README_zh_hant.md) 斜面法的組合 B 量測（不需要列印道具），再給泡棉墊設定材質。

## 預覽與顏色

`preview*.jpg` 這些算圖是顏色的參考。Blender 以物理單位匯入 RectLight，並把 DomeLight 的強度當作 world strength 匯入；script 補上匯入器會丟掉的 dome 色溫。view transform 用 Standard，相機的白平衡對準燈管，曝光則以燈管正下方燈箱底板上的光量測。隱藏手臂後，放在那裡的 `#E4BD68` 測試卡渲染出來是 `(225, 187, 106)`。離開那個位置，色相維持不變，但亮度會跟著光線變化：靠近燈管兩端和在手臂的陰影裡，測試卡約暗 6 到 8 %，而離燈管較近的表面會更亮，甚至可能過曝。

viser 預覽是用來轉動視角和觀看模擬的。它的 three.js canvas 會套用 viser 沒有開放設定的 ACES tone mapping，讓顏色變淡。Newton 不會匯入光源或自發光材質，所以 viewer 用 three.js 的 RectAreaLight 模擬燈管，用和燈管同比例的 ambient light 模擬室內 dome，並把擴散罩重畫成自發光的 glTF。

和 workshop 場景的差異：

- `side_cam` 是裝在示意直立支架上的 C920，位置是為這個燈箱選定的，不是 workshop 支架固定相機的位置。
- 板子和墊子使用本機的 `UsdPreviewSurface` 材質，而不是遠端的 MDL，所以檔案可以離線載入，在 Newton 和 Blender 裡都能用。
- workshop 細長的 RectLight 燈條換成上面的燈管，45.7 × 30.5 cm、6 mm 厚的橡膠墊換成 A4 泡棉墊，randomize 的 HDRI dome 換成單純的室內 dome。
