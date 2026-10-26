# scripts/real

[English](README.md) | 繁體中文

實體 SO follower 與相機用的工具。全部的列表見 [scripts](../README_zh_hant.md)；這一頁是對照實機相機與模擬的說明。

## 對照實機相機

以下三個工具把實體的 `front_cam`、`gripper_cam` 和模擬為它們渲染的畫面拿來對照。它們只做比對，不會修改相機或場景。

| 工具                  | 執行環境            | 用途                                                                         |
| --------------------- | ------------------- | ---------------------------------------------------------------------------- |
| `calibrate_camera.py` | uv，依 PEP 723 標頭 | 在 640 × 480 下校正 webcam 的內參，依 OpenCV 的 Python 校正教學              |
| `compare_camera.py`   | uv，依 PEP 723 標頭 | 透過場景的鏡頭，把 webcam 即時畫面疊在資料集中同一台相機的畫面上             |
| `hold_pose.py`        | uv，依 PEP 723 標頭 | 讓實體 follower 停在資料集某一幀的關節狀態，補上伺服馬達的下垂，最後放回原位 |

**1. 內參，每台相機做一次。** 照 [experiments/mahjong 的「相機內參校正」](../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正)產生棋盤格，以 100 % 比例列印，固定在平整的板子上，再量一格的邊長。先設定好相機的對焦，因為內參只在量測時的對焦下成立；兩個 script 都不會設定對焦或曝光。

```sh
uv run scripts/real/calibrate_camera.py outputs/camera_calib/front_cam \
  --camera 0 --square-mm 20.0
```

畫面畫出棋盤角點時按 Space 存一張，共存 20 到 30 個視角：有近有遠，傾斜到約 45 度，棋盤要碰到畫面的每一邊和每個角落。按 `q` 會用存下的影像校正，印出每張的重投影誤差，並把 `intrinsics.json` 寫在影像旁邊。不加 `--camera` 時只重新校正，例如刪掉一張誤差大的影像之後。用已知針孔鏡頭（有雜訊、無畸變）渲染的 20 個視角測試時，焦距誤差在 0.2 % 以內，主點誤差在 0.5 px 以內。

**2. `front_cam`。** 把場景擺成和參考幀相同，再移動實體 C920，直到墊子和牆面對齊：

```sh
uv run scripts/real/compare_camera.py --camera 0 --key front_cam \
  --intrinsics experiments/mahjong/results/camera_calib/front_cam/intrinsics.json \
  --dataset dataset/mahjong_v1/reach07_v0 --episode 0 --frame 0
```

即時畫面會先透過場景中那台相機的鏡頭重新映射，鏡頭參數讀自 `assets/scenes/mahjong/env.usda`。這樣實體鏡頭的畸變和焦距差異就消掉了，剩下的差異只來自相機的位姿。按鍵：`1` 混合，`2` 把模擬畫面的邊緣疊在即時畫面上，`3` 在兩者之間閃爍切換，`[` `]` 調整混合比例，`g` 格線，`s` 存到 `outputs/compare_camera/`。每個 episode 的牌位置都是隨機的，請以固定不動的物件對齊。要直接量出實體相機的位置，改用 [`locate_front_cam.py`](locate_front_cam.py)，它用墊子上的棋盤計算。

**3. `gripper_cam`。** 第 0 幀時腕部相機只看到夾爪，所以這一幀只檢查支架和鏡頭：手臂的姿勢不會讓夾爪在畫面中移動，只有夾爪的開合會。它的鏡頭是 `assets/scenes/mahjong/layout.json` 交給 Isaac Lab 的那組（`cameras.gripper_cam`）。之後夾爪移到墊子上方的畫面則會檢查整條鏈，包括手臂的校正。先讓手臂處於可以回去的休息姿勢，在一個終端機讓手臂停在該幀的狀態，在另一個終端機比對：

```sh
uv run scripts/real/hold_pose.py \
  --port <port> --id <robot id> \
  --dataset dataset/mahjong_v1/reach07_v0 --episode 0 --frame <frame>
uv run scripts/real/compare_camera.py --camera 1 --key gripper_cam \
  --intrinsics experiments/mahjong/results/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
  --dataset dataset/mahjong_v1/reach07_v0 --episode 0 --frame <frame>
```

`hold_pose` 以每秒 15 度移動目標，再依量到的誤差逐步修正每個目標（離狀態最多 5 度），直到每個關節的誤差都在 0.3 以內，然後印出剩下的誤差和用上的修正量。按 Enter 會讓手臂回到起始位置並釋放力矩。在實體手臂上用它停在錄下的懸停姿勢量過尖點高度（[第一次實機測試](../../experiments/mahjong/v1_pi05_real_first_test_zh_hant.md)）；測試是讓它控制一個模擬會下垂的 follower。

要用這樣的畫面擬合腕部支架的角度，見[腕部相機](../../assets/robots/so_follower/docs/wrist_camera_zh_hant.md)。
