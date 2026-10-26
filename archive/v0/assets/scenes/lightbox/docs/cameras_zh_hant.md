# 相機

[English](cameras.md) | 繁體中文 · [燈箱場景](../README_zh_hant.md)

`scene.usda` 有兩台相機，都和 [workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop) 的任務環境（commit `ce807d9` 的 `task_env_cfg.py`）一樣是 640 × 480：手臂的腕部 webcam，以及放在 workshop 外部相機位置的一台 Logitech C920。它們的參數記錄在 `customData["camera"]`。

| 相機          | Prim                                     | 位置                                                                                              | 水平視角       |
| ------------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------- | -------------- |
| `gripper_cam` | 手臂的 `camera_mount/webcam/optics` 底下 | webcam 的鏡頭，在 `gripper` link 座標系中的 (-0.005, 0.068, -0.026) m，偏離其軸線 36.1 度朝向夾爪 | 41.25 度，實測 |
| `side_cam`    | `/Scene/side_cam`                        | 一台 C920 裝在墊子左緣旁的直立支架上，鏡頭在桌面上方 0.30 m，往下看 54 度                         | 54.6 度，實測  |

- **腕部相機。** Vinmooog webcam，上下顛倒安裝，所以夾爪出現在畫面下方；實機畫面在軟體裡轉 180 度來配合。焦距 3.6 mm 是商品頁的數值；aperture 依 2026-10-03 在 640 × 480 下[校正](../../../../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正)出的視角設定，相當於焦距 850 px。實體鏡頭的畸變和主點 (373, 214) 沒有模擬。見 [`assets/robots/so_follower`](../../../../../../assets/robots/so_follower/README_zh_hant.md)。
- **側面相機。** 一台 Logitech C920。Logitech 標示的焦距為 3.67 mm，1080p 時視角為 70.42 x 43.3 度（來源：[C920 Technical Specifications](https://support.logi.com/hc/en-us/articles/360023307294-C920-Technical-Specifications)，可靠度第 2 級，廠商發布；限制：只有 1080p 的數值）。2026-10-03 在 640 × 480 下[校正](../../../../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正)實體相機，焦距 620 px，垂直 42.36 度、水平 54.6 度，比最初依 1080p 數值假設的垂直 43.3 度窄；這個值記在 `scripts/lightbox/build_lightbox.py` 的 `C920_VERTICAL_FOV_DEG`。實體鏡頭的畸變（畫面邊緣最多約 6 px）和主點 (329, 245) 沒有模擬。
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

- **Randomization。** 沿用 workshop 外部相機 ±2 cm（z 為 ±1 cm）和 ±0.05 rad 的姿勢擾動，記錄為 `position_jitter_m`、`rotation_jitter_rad`。`env.lightbox.isaaclab.scripted --randomize camera` 會在 Reach task 套用它們；C920 機身不會跟著相機動，所以往後移進機身的偏移會改成往前（見 [experiments/mahjong](../../../../../../experiments/mahjong/v0_pipeline_zh_hant.md#domain-randomization選用reach-task)）。

`src/env/lightbox/newton/scene.py` 裡的 `Cameras` 用 Newton 的 ray-traced `SensorTiledCamera` 渲染彩色、深度和 shape index，用一個朝下的光源代替燈管，並開啟貼圖。兩台相機在兩個 CPU 核心上每幀約 0.2 秒。兩種 viewer 都會在 GUI 裡顯示彩色影像、在場景中顯示視錐，每個模擬秒更新兩次。
