# v1 Reach07 七種牌面：pi0.5 在 MacBook Pro 上的推論速度（2026-10-09）

接續 [v1 Reach07 七種牌面](v1_pi05_reach07_v0faces_zh_hant.md)。目標：判斷 pi0.5 在本機 MacBook Pro（MPS）上，用兩個視角的影像推論，速度夠不夠驅動實體 SO-101。實機評估的規劃見 [README 的 4.4](real_robot_zh_hant.md#44-實機評估尚未實作)。

## 結論

1. **兩個視角推一個 chunk：fp32 約 376 ms，bf16 約 189 ms。** 這是 [tc-huang/pi05_mahjong_v1_reach07_v0faces_vision](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_v0faces_vision)（`main`，解凍 SigLIP 練 10,000 步）在評估錄影上的 p50。推論時間只取決於架構與設定，換成用 libero 權重量也是 fp32 371 ms、bf16 191 ms。
2. **bf16 的輸出和 fp32 幾乎相同。** noise 相同時，前五個關節平均差 0.04°；同一幀換一個 noise seed，fp32 自己就差 0.68°，約是 bf16 誤差的 17 倍。實機推論用 bf16 即可，記憶體也從 16.2 GiB 降到 9.2 GiB。
3. **Mac 上的輸出和 CUDA 上一致。** MPS fp32 的 chunk 和評估時在 CUDA 上算出、實際執行的 chunk 差 0.70°，跟換 noise seed 的差距相同。
4. **30 Hz 控制要用非同步推論。** bf16 的 189 ms 約是 5.7 個控制步。2026-10-10 的實機測試改用同步推論：LeRobot 的 RTC 在每回合第一個 chunk 跳過了約 16 個動作，見[第一次實機測試](v1_pi05_real_first_test_zh_hant.md#問題-1rtc-在第一個-chunk-跳過了-16-個動作)。
   - `lerobot.async_inference`（policy server 加 robot client）邊執行邊推下一個 chunk。預設剩 25 個動作（約 833 ms）時送出請求，fp32 也來得及。
   - 同步執行時，推論期間手臂會停住：`n_action_steps=50` 時每 1.67 s 停約 0.19 s；評估用的 `n_action_steps=10` 則每動 0.33 s 就停 0.19 s，不適合實機。

## 環境

| 項目 | 值                                                                                                     |
| ---- | ------------------------------------------------------------------------------------------------------ |
| 機器 | MacBook Pro 16 吋，Apple M5 Max，128 GB unified memory，macOS 26.6.2                                   |
| 軟體 | repository 的 uv 環境：Python 3.12、torch 2.11.0（MPS）、LeRobot 0.6.1                                 |
| 設定 | batch 1，不用 `torch.compile`，chunk 50 步，10 步 denoise（另測 5 步），prompt 補到 80 或 200 tokens   |
| 計時 | preprocessor、`predict_action_chunk`、postprocessor 合計，前後都等 MPS 算完（`torch.mps.synchronize`） |

## 1. 用真實 checkpoint 量（主要結果）

模型：`tc-huang/pi05_mahjong_v1_reach07_v0faces_vision` 的 `main`，fp32 訓練，輸入 `front_cam`、`gripper_cam`（640 × 480）、六個關節位置與指令，processors 用 checkpoint 自帶的（prompt 80 tokens）。

輸入：`outputs/v1_reach07/datasets/eval_pi05_reach07_v0faces_vision10k/`，也就是這個 checkpoint 的閉環評估錄影，28 回合各取第 10 與第 40 幀，共 56 幀。評估時每 10 幀換一個 chunk，所以這兩幀都是 chunk 的起點，錄下的接下來 10 個動作就是評估時那個 chunk 的前 10 步。

錄影的 `agent_pos` 與 `action` 是 server 的弧度，先用 `src/data/sim_to_lerobot.py` 的 `to_lerobot_units` 換成資料集的單位（角度，夾爪 0 到 100）。夾爪範圍 -10° 到 100°：`assets/scenes/mahjong/so101.usda` 沒有覆寫夾爪的限制，沿用上游 `Physics.usda`。換算後夾爪的 q99 是 9.1，和 checkpoint normalizer 的 `observation.state.q99` 相同。

每個 dtype 先暖機 3 次，再量 56 幀；每幀固定 noise seed。

| dtype                | mean   | p50    | p90    | max    | MPS 記憶體 |
| -------------------- | ------ | ------ | ------ | ------ | ---------- |
| fp32（訓練時的精度） | 378 ms | 376 ms | 394 ms | 397 ms | 16.2 GiB   |
| bf16                 | 189 ms | 189 ms | 192 ms | 202 ms | 9.2 GiB    |

載入模型約 83 到 86 s，只影響啟動。

### bf16 與 fp32 的輸出差異

基準是 MPS fp32 的 chunk；前五個關節（角度）與夾爪（0 到 100）的平均絕對差：

| 比較對象                                 | 前 10 步：手臂平均 | 手臂最大 | 夾爪平均 | 50 步：手臂平均 | 手臂最大 |
| ---------------------------------------- | ------------------ | -------- | -------- | --------------- | -------- |
| bf16，noise 相同                         | **0.04°**          | 0.47°    | 0.00     | 0.05°           | 0.65°    |
| fp32，換一個 noise seed                  | 0.68°              | 5.91°    | 0.08     | 0.79°           | 12.92°   |
| 評估時 CUDA 上算出的 chunk（noise 不同） | 0.70°              | 8.62°    | 0.07     |                 |          |

- bf16 造成的差異遠小於模型本身的隨機性，不會改變行為。
- CUDA 那一列只有前 10 步，因為評估只執行了每個 chunk 的前 10 步。它和換 noise seed 的差距一樣，表示 MPS 與 CUDA 的行為一致，也表示上面的單位換算是對的；換算錯的話，差距會遠大於 noise。

## 2. 用 libero 權重量不同設定

下載 checkpoint 前先用本機已有的 `lerobot/pi05_libero_finetuned` 量。架構相同（PaliGemma 2B 加 300M action expert），把輸入改成 SO-101 的兩個 640 × 480 相機、6 維 state 與 action，不加空相機，normalizer 用假的統計值，影像與 state 隨機產生，輸出沒有意義。每個設定暖機 3 次、量 20 次。

| dtype | prompt tokens | denoise 步數 | p50    | p90    | MPS 記憶體 |
| ----- | ------------- | ------------ | ------ | ------ | ---------- |
| bf16  | 200（預設）   | 10           | 206 ms | 207 ms | 9.2 GiB    |
| bf16  | 80            | 10           | 191 ms | 195 ms | 9.2 GiB    |
| bf16  | 80            | 5            | 147 ms | 148 ms | 9.2 GiB    |
| fp32  | 80            | 10           | 371 ms | 375 ms | 16.2 GiB   |
| fp32  | 200           | 10           | 413 ms | 417 ms | 16.2 GiB   |

- preprocessor 約 2 ms，postprocessor 約 0.5 ms，幾乎所有時間都在模型。
- 從 5 步與 10 步的差推算，bf16 的影像與 prompt 前段約 100 ms，每個 denoise 步約 9 ms。
- prompt 從 200 縮到 80 tokens，bf16 快約 15 ms，fp32 快約 42 ms。

## 還沒量的部分

- 實體相機與 serial 的 I/O：USB 擷取、解碼、讀寫馬達的時間沒算進去。
- 長時間執行：每個設定只量幾十次，沒測持續跑幾十分鐘後的降頻。
- `torch.compile` 在 MPS 上的效果。
- 非同步推論在實機上的端到端表現，以及 chunk 交接處的動作是否連續。
- 這個 checkpoint 只在模擬裡訓練過；速度夠用，不代表實機上做得到。

## 其他

- 從這台電腦的網路下載 16.6 GB 的 checkpoint 花了 3 小時 35 分，平均約 1.3 MB/s，下載期間頻寬被佔滿。第一次下載在 21 分鐘時因為 `error decoding response body` 中斷，由另一個同時等著的下載接手。
- 結果與腳本在 `outputs/v1_reach07/mac_inference/`（不進 git）：
  - `bench_ckpt.py`：第 1 節，載入 checkpoint、讀評估錄影、計時並存下 chunk，要加 `PYTHONPATH=src`；
  - `compare.py`：第 1 節的輸出比較；
  - `bench_pi05.py`：第 2 節；
  - `fp32.npz`、`bf16.npz`：56 個 chunk、換 noise 的 chunk、錄下的動作與每次的時間；
  - `ckpt_run.log`：第 1 節的數字，由 npz 重算。
