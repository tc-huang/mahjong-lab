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

| 檔案                                                   | 內容                                                                               |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| `lightbox.usda`                                        | 五片白色硬質 PP 板和燈管                                                           |
| `foam_pad.usda`                                        | 一張 A4（29.7 × 21 cm）、2 mm 厚的黑色泡棉墊                                       |
| `scene.usda`                                           | 一個台座、放在上面的燈箱、手臂、墊子、一張紅中、一個托盤和兩台相機                 |
| `preview.usda`                                         | `scene.usda` 再加上第二張已放進托盤的牌；預覽圖載入這個檔，訓練用的是 `scene.usda` |
| `scene_stand.usda`                                     | 拿掉托盤的 `scene.usda`，用來把牌立起來；墊子位置不變                              |
| `scene_hand.usda`                                      | `scene_stand.usda` 再加一張青發，用來把兩張牌並排立起來                            |
| `scene_rack_one.usda`                                  | `scene_stand.usda` 再加上麻將牌架，用來把一張牌立進牌架、靠著端擋                  |
| `scene_rack.usda`                                      | `scene_hand.usda` 再加上麻將牌架，用來把兩張牌當作手牌立進牌架                     |
| `scene_pick.usda`                                      | 牌架和墊子上的五張牌，用來只把二萬放進牌架                                         |
| `scene_sequence.usda`                                  | 和 `scene_pick.usda` 相同的配置，用來依序把一萬、二萬、三萬放進牌架                |
| `preview_rack.usda`                                    | 兩張牌都放進牌架的 `scene_rack.usda`，用於牌架的預覽圖                             |
| [`objects/tray/`](../../../../../assets/objects/tray/) | 可列印的托盤（STL，單位為公釐），以及同樣的托盤用於模擬                            |
| [`objects/rack/`](../../../../../assets/objects/rack/) | 可列印的麻將牌架（STL，單位為公釐），以及同樣的牌架用於模擬                        |
| [`objects/c920/`](../../../../../assets/objects/c920/) | 由 `scripts/lightbox/build_c920.py` 繪製的 Logitech C920 webcam，作為側面相機      |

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

手臂是 [`assets/robots/so_follower`](../../../../../assets/robots/so_follower/README_zh_hant.md)：這裡用來代表實體 SO-100 的 SO-101 模型，用 The Robot Studio 為 Vinmooog webcam 設計的腕部支架取代 Menagerie 的相機支架，並用 LeRobot 驅動下的 STS3215 伺服馬達參數取代 Menagerie 偏硬的參數。下面的 scripted policy 是在 Menagerie 的支架和伺服參數上調好的。換成 webcam、STS3215 伺服馬達並加上 `ServoFeedforward` 之後，pick-and-place 和立牌的結果如下文。在 seed 0 下用 `scripts/newton/benchmark_newton_tasks.sh` 各跑 100 個 episode：兩種托盤、立牌，以及只放紅中的牌架（`--task rack_one`）都是 100 個全部成功，紅中、青發都放進牌架則是 99 個成功。兩張牌的手牌在 5 個 episode 的檢查中只有 1 個成功，間隙 3.5 到 4.3 mm，超過 3 mm 的上限。下文中兩張牌的手牌、牌架和從多張牌中挑選的其他結果，都是在偏硬的伺服參數下量的。

## 材質與室內光

板子是白色硬質聚丙烯：在 `UsdPreviewSurface` 中，diffuse 約 `#F0F0ED`，roughness 0.4，IOR 1.49。顏色和 roughness 是估計值，不是量測值；1.49 是 PP 常見的折射率。

`scene.usda` 用 `/Scene/RoomLight` 照亮房間，這是一個均勻的 `DomeLight`，用來代替天花板燈。目前還沒有實測，所以採用一般室內的數值：水平面 500 lux（159 nits，因為 L nits 的均勻 dome 會產生 pi \* L lux），色溫 4000 K。`customData["room_light"]` 存放假設的 randomization 範圍：300 到 1000 lux、2700 到 6500 K。

手臂本身的十一個列印件就是 Bambu Lab PLA Basic Gold（10401），`#E4BD68`，STS3215 伺服馬達和黑色 PLA 的 webcam 支架是黑色；見 [`assets/robots/so_follower`](../../../../../assets/robots/so_follower/README_zh_hant.md)。要用其他 PLA 顏色，執行 `uv run scripts/lightbox/fetch_bambu_pla_colors.py`；它會把色表寫到 `assets/filament/`，並列入 gitignore，因為色表來源隨附於 AGPL-3.0 授權的 Bambu Studio。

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

## 文件

| 文件                                                 | 內容                                                         |
| ---------------------------------------------------- | ------------------------------------------------------------ |
| [放置托盤與麻將牌架](docs/trays_and_rack_zh_hant.md) | 牌形托盤、圓形托盤與牌架的設計、列印和擺放                   |
| [相機](docs/cameras_zh_hant.md)                      | 側面相機與腕部相機的校正、擺放，以及實體相機怎麼架設         |
| [Scripted policy](docs/scripted_policies_zh_hant.md) | 夾放、把牌立起來、兩張牌的手牌、放進牌架，以及從多張牌中挑選 |

## 模擬器注意事項

- 把 `scene.usda` 載入 Newton 時，要先呼叫 `SolverMuJoCo.register_custom_attributes(builder)`，並帶上 `schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()]`。少了它們，手臂的 `MjcActuator` prim 會被丟掉，手臂會垮下來。
- `/Scene/PhysicsScene` 設定了 MuJoCo 的 elliptic friction cone 和 `impratio` 10，從 `so101.usda` 自己的 physics scene 複製而來，場景並沒有引用那個 physics scene。如果用預設的 pyramidal cone 和 `impratio` 1，夾住的牌在一秒內就會從 gripper 滑出去。
- 在 Newton 的 MuJoCo solver 下，牌的圓角 convex-hull collider 會穿過 box collider 往下沉，XPBD 則撐得住。所以 `scene.usda` 把牌的碰撞近似設為 `boundingCube`，誤差在牌 1 mm 的圓角半徑以內。板子和墊子的 collider 也是 `boundingCube`，對它們來說是精確的。
- 牌和它接觸的表面之間的摩擦。Newton 的 MuJoCo 對兩個 geom 取 `priority` 較高那一個的摩擦；`priority` 相同時取兩者中較大的值。PhysX 則把兩個材質取平均，除非某個材質指定了別的合併模式。

  | 牌對           | Newton（MuJoCo），滑動 | PhysX，靜 / 動 | 來源                                                                                                                                                                                                                                                                 |
  | -------------- | ---------------------- | -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | 夾爪           | 0.2                    | 0.25 / 0.2     | 3D 列印 PLA 的乾摩擦文獻值，見[夾爪摩擦](../../../../../assets/robots/so_follower/docs/physical_model_zh_hant.md#夾爪摩擦)                                                                                                                                           |
  | 托盤、牌架     | 0.2                    | 0.25 / 0.2     | 同一組係數，`scripts/lightbox/build_trays.py` 的 `PLA_FRICTION`；`bind_pla_physics` 把這個材質綁到每個托盤和牌架的碰撞形狀上，並和夾爪一樣設 MuJoCo `priority` 1、PhysX 的 `min` 合併模式。不這樣設的話，會由牌自己較大的摩擦勝出                                    |
  | 另一張牌       | 0.4                    | 0.5 / 0.4      | 牌自己的暫定值（`assets/objects/mahjong`）                                                                                                                                                                                                                           |
  | 泡棉墊、燈箱板 | 1.0                    | 0.5 / 0.45     | 沒有來源：泡棉墊和燈箱都沒有物理材質，Newton 用 `ShapeConfig` 的預設值 1.0，Isaac Lab 用預設材質 0.5 / 0.5，再和牌的值合併。PhysX 欄是依這些預設值推得的，PhysX 沒有實際跑過。沒有合適的文獻值：EVA 泡棉的摩擦隨孔隙率和負載變化很大，找到的資料也都不是對塑膠牌量的 |

  泡棉墊是唯一還停在模擬器預設值的接觸，兩個模擬器的值也不一致。用 [`experiments/todo/friction`](../../../../../experiments/todo/friction/README_zh_hant.md) 斜面法的組合 B 量測（不需要列印道具），再給泡棉墊設定材質。

## 預覽與顏色

`preview*.jpg` 這些算圖是顏色的參考。Blender 以物理單位匯入 RectLight，並把 DomeLight 的強度當作 world strength 匯入；script 補上匯入器會丟掉的 dome 色溫。view transform 用 Standard，相機的白平衡對準燈管，曝光則以燈管正下方燈箱底板上的光量測。隱藏手臂後，放在那裡的 `#E4BD68` 測試卡渲染出來是 `(225, 187, 106)`。離開那個位置，色相維持不變，但亮度會跟著光線變化：靠近燈管兩端和在手臂的陰影裡，測試卡約暗 6 到 8 %，而離燈管較近的表面會更亮，甚至可能過曝。

viser 預覽是用來轉動視角和觀看模擬的。它的 three.js canvas 會套用 viser 沒有開放設定的 ACES tone mapping，讓顏色變淡。Newton 不會匯入光源或自發光材質，所以 viewer 用 three.js 的 RectAreaLight 模擬燈管，用和燈管同比例的 ambient light 模擬室內 dome，並把擴散罩重畫成自發光的 glTF。

和 workshop 場景的差異：

- `side_cam` 是裝在示意直立支架上的 C920，位置是為這個燈箱選定的，不是 workshop 支架固定相機的位置。
- 板子和墊子使用本機的 `UsdPreviewSurface` 材質，而不是遠端的 MDL，所以檔案可以離線載入，在 Newton 和 Blender 裡都能用。
- workshop 細長的 RectLight 燈條換成上面的燈管，45.7 × 30.5 cm、6 mm 厚的橡膠墊換成 A4 泡棉墊，randomize 的 HDRI dome 換成單純的室內 dome。
