# VLABench 麻將任務

[English](vlabench_mahjong.md) | 繁體中文

[VLABench](https://github.com/OpenMOSS/VLABench)(arXiv 2412.18194)是別人做的 benchmark,自己就有麻將任務。這一頁拿它當麻將工作的外部檢查,問兩件事:官方的 pi0.5 在這些任務上,是否做到 model card 寫的成績?同一套訓練配方只用麻將資料,會得到什麼?本 repo 的麻將環境完全不依賴這些內容。

以下的**作者**一律指 VLABench 的作者:benchmark 背後的團隊,他們也在 Hugging Face 上發布了 `VLABench/*` 的 checkpoint 與資料集,以及 model card 指定的 openpi fork([Shiduo-zh/openpi](https://github.com/Shiduo-zh/openpi),branch `pi05`)。

## 任務與 track

- `select_mahjong`:一排 6 或 7 張牌,沒有兩張相同;把指定的牌撿到墊子上。
- `select_unique_type_mahjong`:撿起某個花色中唯一的那張牌。
- model card 回報 track 1、2、3、4、6。Track 1、2、4、6 是 `select_mahjong`(依序為 in distribution、cross category、semantic instruction、unseen texture);track 3(common sense)是 `select_unique_type_mahjong`。model card 把 track 3 標成 `select_mahjong`,但該 track 的設定檔裡只有 `select_unique_type_mahjong`,所以拿它來比較。
- 目標牌最後落在墊子上才算成功。每個 cell 取該 track 固定清單的前 50 個 episode,每個 episode 最多 200 步,每 5 步重新規劃一次。

## 結果

成功數除以保留的 episode 數;VLABench 的 `Evaluator` 會排除崩潰的 episode(看到的崩潰都是 MuJoCo 的 `mjWARN_BADQACC`)。

| 模型                                        | Track 1         | Track 2         | Track 3        | Track 4        | Track 6        |
| ------------------------------------------- | --------------- | --------------- | -------------- | -------------- | -------------- |
| `VLABench/pi05-primitive-10task`,model card | 0.38            | 0.27            | 0              | 0.205          | 0.217          |
| `VLABench/pi05-primitive-10task`,本地重跑   | 0.289 (13 / 45) | 0.261 (12 / 46) | 0.051 (2 / 39) | 0.111 (5 / 45) | 0.130 (6 / 46) |
| 重跑的 Wilson 95%                           | 0.177 到 0.434  | 0.156 到 0.403  | 0.014 到 0.169 | 0.048 到 0.235 | 0.061 到 0.257 |
| 只用麻將資料微調的 pi0.5                    | 0.023 (1 / 43)  | 0.020 (1 / 49)  | 0.020 (1 / 49) | 未跑           | 未跑           |
| 微調模型的 Wilson 95%                       | 0.004 到 0.121  | 0.004 到 0.107  | 0.004 到 0.107 | 未跑           | 未跑           |

- **重跑的結果在抽樣誤差內與 model card 一致。**沒有任何一個 cell 有顯著差異(Fisher exact test,p 介於 0.19 到 1.00),五個 cell 合計是 0.172 對 0.216(p = 0.25)。有三個 cell 偏低,但每個 cell 只有約 45 個 episode,無法判斷是系統性差異還是運氣。model card 沒說每個 cell 算了幾個 episode,檢定時假設是 50。
- **只用麻將資料訓練,成功率約 2%**,官方用十個任務一起訓練的模型是 26% 到 29%。多數 episode 連牌都撿不起來,它的 intention score(靠近正確目標的頻率)約為官方模型的一半。
- 每個數字都只有一個來源:[`experiments/vlabench/results/`](../experiments/vlabench/results/) 下的 `summary.md` 與 `metrics.json`(`pi05-primitive-10task_20261009_050502` 與 `pi05_vlabench_mahjong_20261009_110847`)。

## 發現

- **27 種數字牌只有 14 種會出現**,訓練資料與五個 track 都一樣。`select_mahjong` 把 `MAHJONGS[::2]` 同時當作 seen 與 unseen 的牌,所以對麻將而言,track 2 並沒有測到沒見過的牌。這是不是疏漏,作者沒有說明。
- **複合任務 `play_mahjong` 沒有官方資料**:它不在 composite 資料集的 167 條指令中,沒有任何 track 用它,也沒有 scripted expert 可以錄製示範。LeRobot 的 `--env.type=vlabench` 可以跑它,但沒有參考數字。
- **資料集的 episode 表除了第一個以外都是錯的**(`VLABench/vlabench_primitive_ft_lerobot_video` 的 `9846a2f`:frame 範圍與資料檔位置)。每個 episode 的長度與影片是對的。訓練時由 `scripts/vlabench/finetune_dataset.py` 依 frame 表重建。
- **作者的 `DeltaActions` 沒有處理 Euler 角的 ±π 接縫。**roll 的訓練目標因此有兩個峰,分別在 0 與 ±2π 附近。在 `select_mahjong` 的 chunk 中,roll 的 delta 有 46.1% 跨過 ±π,yaw 是 22.2%([統計表](../experiments/vlabench/results/roll_wrap.md))。只用麻將訓練的模型有 11.6% 的 chunk 預測落在兩峰之間,約第 60 步之後手腕翻過去、手臂甩開。這是它只有 2% 的主要解釋,但不是對照實驗的結論:修正(把 delta 包回 (-π, π])還沒試過。
- **就已檢查的範圍,pipeline 不是原因**:把一個訓練 episode 的 frame 餵給 server,10 步 chunk 與示範平均差 1.12 cm(原地不動是 2.76 cm),夾爪開合 100% 一致;client 端則是作者自己的 `eval.py`。

## 未解的問題

- 官方 checkpoint 是否有同樣的接縫問題,目前不知道。它在 track 1 也只有 29%,但失敗的 episode 既沒看過影片,也沒量測過。
- 重跑只有一次,每個 cell 約 45 個 episode,所以小於約 0.2 的差異分辨不出來。
- 微調模型沒有跑 track 4 與 6。它的 `summary.md` 把這兩個 track 列為 50 個崩潰,是因為沒有東西可讀,不是真的崩潰。
- 微調模型與作者的設定不只差在資料(batch 16 對 32、fp32 對 bf16、沒有 EMA、word embeddings 仍會更新);這些差異都還沒有單獨量測。
- `src/vlabench/open_loop.py` 只用隨機權重的替身測過流程,還沒在真正的 checkpoint 上跑過。

## 復現

每個 run 的 `run.json` 與 `client-freeze.txt` 已釘住所有版本。

| 項目       | 官方 checkpoint 重跑                                      | 微調模型                                                                                   |
| ---------- | --------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| Checkpoint | `VLABench/pi05-primitive-10task@f658a8b`                  | `tc-huang/pi05_vlabench_mahjong@2f4e82f`                                                   |
| Policy 端  | openpi fork `788ef1f`,config `pi05_ft_vlabench_primitive` | `src/vlabench/openpi_server.py` 服務 LeRobot checkpoint                                    |
| 評測端     | VLABench `cf588fe`,fork 的 `examples/vlabench/eval.py`    | 相同                                                                                       |
| 套件       | `UV_EXCLUDE_NEWER=2025-11-11`                             | 相同                                                                                       |
| 訓練資料   | 沒有重新訓練                                              | `VLABench/vlabench_primitive_ft_lerobot_video@9846a2f` 的 500 個麻將 episode,55,706 frames |
| 機器       | RunPod A40,約 1.3 小時,約 $0.65                           | 訓練用 RTX PRO 6000 約 3.3 小時,約 $8.3;評測用 A40 約 $0.9                                 |

```sh
# the rerun: all five mahjong cells, 50 episodes each (after the cluster is set up)
sky exec vlabench archive/cloud/skypilot/vlabench_eval.yaml --env PARALLEL=5
```

環境建置、與作者指示的差異、訓練指令都寫在下方列的記錄裡。結果跨機器不會逐位元相同:flow matching 會抽樣雜訊,而且作者用 8 張 H100,這裡用一張 A40。

## 相關位置

| 內容                     | 位置                                                                                                                                     |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| 三篇詳細記錄(中英成對)   | [`experiments/vlabench/`](../experiments/vlabench/README_zh_hant.md):重現、官方資料集、微調                                              |
| 兩個 run 的原始結果      | [`experiments/vlabench/results/`](../experiments/vlabench/results/)                                                                      |
| 官方資料集的麻將 episode | [`experiments/vlabench/mahjong_episodes.md`](../experiments/vlabench/mahjong_episodes.md),由 `scripts/vlabench/mahjong_episodes.py` 產生 |
| 程式碼                   | `src/vlabench/`(`openpi_server.py`、`open_loop.py`)、`scripts/vlabench/`                                                                 |
| 雲端任務                 | `archive/cloud/skypilot/vlabench_eval.yaml`、`archive/cloud/skypilot/vlabench_train.yaml`                                                |
