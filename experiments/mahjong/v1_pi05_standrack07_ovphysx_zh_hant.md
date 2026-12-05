# v1 StandRack7TwosFaces：ovphysx 資料上的 pi0.5 與失敗分析（2026-11-02 到 11-03）

> **引用請用有錄影的 84 回合評估。** 下面 11-02 到 11-03 的四組 0/28 沒有公開逐回合結果。11-22 用續練模型（`..._split_full_from30k` 的 `main`）重評 84 回合並錄成資料集，`n_action_steps` 10 與 25 都是 0/84，見[25 步與 10 步、84 回合](#25-步與-10-步84-回合11-22)。

在 ovphysx 重錄的 1,000 回合（不分上下）上練 pi0.5，先後試 delta action、絕對動作、從 30K 續練 20K，以及每 5 步重新推論。全部 0/28。同一套流程在 [Tray7TwosFaces](v1_pi05_tray07_ovphysx_zh_hant.md) 上是 53/84（11-22 錄影重評 10 步為 55/84），所以問題較可能在這個 task 的資料或難度，不在流程。

## 結論

1. **所有設定都是 0/28，連牌都沒有穩穩夾起。** 28 回合 4 組共 112 回合，最大抬起高度 41 mm，只有 delta 的一回合。
2. **失敗在最前面的靠近。** 離目標最近的中位數約 100 mm，每組 16 到 22 回合始終在 80 mm 以外；Tray 30K 是 3.5 mm，沒有一回合超過 21 mm。
3. **模型照示範的流程走，但沒有對準、也不知道沒夾到。** 續練後的模型多半不再撞牌，改成合爪、移到牌墊右側後停到時間到（21 個時間到有 16 個結束時夾爪合著，手上沒有牌）。這是看 3 支影片加每回合統計的判讀，評估沒有留下關節 trace，影片也還對不回回合編號。
4. **多練 20K 和多一倍推論次數都沒有讓距離明顯變近。** 續練 107 mm，`N_ACTION_STEPS=5` 94 mm，差距在雜訊內。
5. **靠近在資料裡佔得少。** 第一次合爪在第 74.5 幀（16 回合的中位數），佔回合 13 %；Tray 同樣第 64.5 幀，佔 32 %。同樣步數與 batch，StandRack 看到的靠近幀只有 Tray 的約 0.41 倍。這是候選原因，還沒有實驗驗證。

## 資料與訓練

資料是 [`tc-huang-mahjong/mahjong_v1_stand_rack07_twos_ovphysx_detour_vary_off5`](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand_rack07_twos_ovphysx_detour_vary_off5)，1,000 回合、673,072 幀。都用 `SPLIT_FRONT_CAM=1`、SigLIP 解凍、batch 12、bf16 autocast、`lerobot/pi05_base` 起（續練除外）。

| Run      | 設定                                                                                     | 模型（`tc-huang-mahjong/` 底下）                                              |
| -------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| delta    | `RELATIVE_ACTIONS=1`，主機被 `--max-hours` 停在 25K                                      | `pi05_mahjong_v1_stand_rack07_twos_ovphysx_detour_vary_off5_split_delta_full` |
| 絕對動作 | 30K                                                                                      | `..._split_full`                                                              |
| 續練     | `BASE_REVISION=step-030000`，新 run 20K，峰值 1e-5，cosine 20K 降到 2.5e-6，warmup 1,000 | `..._split_full_from30k`                                                      |

續練在 RTX PRO 6000 WS（$1.34/h）上每秒 1.16 步，約 4.8 小時。續練的新 run 步數從 0 算，20K 約等於總步數 50K，資料看過約 0.9 遍。

## 評估

`cloud/jobs/eval.yaml`，`PHYSICS=ovphysx`，`TASK=stand_rack`，14 個環境、28 回合、seed 1,000,000 起，`--settle-steps 10`。

| 模型         | `N_ACTION_STEPS` | 成功 | 推牌 | 時間到 | 80 mm 外 | 最近的中位數 | 夾在手上 | `eval_s` |
| ------------ | ---------------- | ---- | ---- | ------ | -------- | ------------ | -------- | -------- |
| delta 25K    | 10               | 0    | 24   | 4      | 22       | 約 100 mm    | 0        | 1397     |
| 絕對動作 30K | 10               | 0    | 20   | 8      | 19       | 105 mm       | 1        | 2906     |
| 續練 20K     | 10               | 0    | 7    | 21     | 18       | 107 mm       | 0        | 1456     |
| 續練 20K     | 5                | 0    | 5    | 23     | 16       | 94 mm        | 0        | 3419     |

`eval_s` 的差距有一部分來自主機（這幾次約 1.4 到 4.3 it/s），不能拿來比 `N_ACTION_STEPS`。

結果在本機的 `outputs/eval/standrack_split_delta_25k`（`mahjong-lab` checkout）與 `standrack_split_30k`、`standrack_from30k_20k`、`standrack_from30k_20k_n5`（`mahjong-lab-main` checkout），不在版控。

## 示範的前段

抽第一個 parquet 的 16 回合。平均動作：手臂在第 30 到 40 幀到位，腕轉標準差到約 50°，肩抬約 20°；第 74.5 幀合爪，之後轉向立牌點。關節峰值速度 7.6°/幀，和 Tray 的 7.7°/幀相同，所以模型抵達的快慢和示範相符。每 10 步重新推論時，到位前只有 2 到 3 次修正機會；但改成每 5 步也沒有明顯改善。

## 沒驗證的

- 模型是選錯牌，還是定位不準：要有 trace，或把影片對回回合。
- 只走直接立起的路線、提高靠近幀的取樣比例，或放慢示範的靠近，哪一個有效：都還沒做。
- 28 回合的誤差很大，只有差距明顯的比較才算數。

## 25 步與 10 步、84 回合（11-22）

上面的評估都是 `n_action_steps` 10 或 5。只練 action expert 的本機實驗裡，同一類模型 10 步是 0、25 到 35 步才有成功，所以用 25 步把續練模型（`..._split_full_from30k` 的 `main`）重評一次：vast.ai community RTX PRO 5000（machine 142694），`cloud/jobs/eval.yaml`，`TASK=stand_rack`、`PHYSICS=ovphysx`、`--settle-steps 10`，seed 1,000,000 起 84 回合，commit `87e4c19`，`RECORD=1`。

- **0/84：** 推牌 43、時間到 41。84 回合裡沒有一次把牌抬起超過 20 mm（`max_lift_mm` 中位數 0）。
- 所以全參數模型的 0 不是重新規劃太頻繁造成的；失敗仍在第一次靠近與夾取。
- 錄影：[`…_split_full_from30k_eval_chunkexec25`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_stand_rack07_twos_ovphysx_detour_vary_off5_split_full_from30k_eval_chunkexec25)；逐回合結果在本機 `outputs/eval/pi05_standrack07_ovphysx_from30k_n25`，不在版控。
- **10 步也是 0/84：** 同一個模型、同樣設定，只把 `n_action_steps` 改成 10（11-22 開始），推牌 37、時間到 47，`max_lift_mm` 最大 1.8 mm。錄影：[`…_split_full_from30k_eval`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_stand_rack07_twos_ovphysx_detour_vary_off5_split_full_from30k_eval)。

## 費用

續練約 $7.3，續練後兩次評估約 $0.45、$0.7。delta 與 30K 的訓練費用沒有另外整理。

## 下一步

1. 讓 stand_rack 的評估也留下 trace，分清選錯牌或定位不準（約 $0.5，要小改程式）。
2. 只留直接立起的路線，並提高靠近幀的取樣比例，從 base 練（LeRobot 沒有現成的權重取樣，要自己寫 sampler）。
3. 能穩定夾起牌之後，才值得考慮 MEM 的短期記憶：現在失敗在前幾秒，歷史幾乎還是開頭的畫面。
