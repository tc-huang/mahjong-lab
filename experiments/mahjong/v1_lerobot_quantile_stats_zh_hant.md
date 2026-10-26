# LeRobot 0.6.1 的分位數統計值：pi0.5 的 state 有兩到三成被截在邊緣（2026-10-13）

合併 [DART 版 tray07_twos](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_dart) 時檢查統計值，發現 LeRobot 0.6.1 存進資料集的 q01 到 q99 不是資料的分位數，而是各回合分位數的平均。pi0.5 用 q01、q99 正規化 state 與 action，state 再切成 256 格寫進 prompt，範圍太窄時，大量的 state 會落在最邊緣的格子。這份紀錄說明問題、查證、對我們資料的影響與修正。

## 結論

1. **LeRobot 0.6.1 的資料集分位數是錯的。** `datasets/compute_stats.py` 的 `aggregate_feature_stats` 把各回合的 q01 到 q99 依幀數加權平均，平均出來的範圍比資料窄。LeRobot 已經在 main 上當成 bug 修正（[#3804](https://github.com/huggingface/lerobot/pull/3804)，2026-08-06 合併），但 0.6.1（2026-08-03）是 PyPI 上最新的版本，還沒有包含。
2. **我們兩個 tray 資料集都受影響。** 各手臂關節的 state 有 12 到 29 %、action 有 12 到 38 % 落在 [q01, q99] 之外；正確的分位數只會有 2 %。tray07_twos 上的 pi0.5 30K 就是在這組統計值下訓練的。
3. **pi0.5 的 state token 因此失去資訊。** 正規化不截斷，切格子（`np.digitize`）把超出範圍的值放進兩端的格子：wrist_roll 在原本的範圍下，10°、30°、60° 都是同一格。action 不受截斷，pi0.5 的輸出可以超出 [-1, 1]，影響只在訓練目標的尺度。
4. **對成功率的影響還沒證實。** 截斷是確定的；它讓 pi0.5 表現變差多少，沒有對照實驗。reach 用同樣有問題的統計值，pi0.5 仍做到 71 到 77 %，所以它不會讓模型學不起來。ACT 用 mean、std 正規化，不受影響。
5. **修正：** 訓練時改用所有幀的分位數，和 openpi 相同。`src/data/global_quantiles.py` 在訓練機上改寫下載下來的資料集的 `meta/stats.json`，`cloud/skypilot/train_pi05.yaml` 以 `GLOBAL_QUANTILES=1` 打開，預設關閉；Hub 上的資料集不動。

## pi0.5 怎麼用 q01、q99

LeRobot 0.6.1 的 pi0.5 前處理（`policies/pi05/processor_pi05.py`），和 openpi 的 `PaligemmaTokenizer.tokenize` 相同：

1. **正規化**（`NormalizerProcessorStep`，模式 `QUANTILES`）：每個維度 `(x - q01) / (q99 - q01) * 2 - 1`，不截斷。
2. **state 切格子**（`Pi05PrepareStateTokenizerProcessorStep`）：`np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1`，結果是 0 到 255 的整數，寫成文字放進 prompt，例如 `State: 165 98 42 ...`。大於 1 的值落在 255，小於 -1 的值成為 -1，兩端各自是一個值。
3. **action**：也用 q01、q99 正規化成訓練目標，輸出再反正規化；pi0.5 的 flow matching head 不限制輸出範圍。

q01、q99 若是資料的第 1 和第 99 百分位，只有約 2 % 的值會超出 [-1, 1]。

## 問題在哪裡

LeRobot 0.6.1 先算每一回合的統計值（`compute_episode_stats`），錄製時逐回合存進 `meta/episodes`，再用 `aggregate_stats` 合成資料集的 `meta/stats.json`。`aggregate_feature_stats` 裡：

```python
quantile_values = np.stack([s[q_key] for s in stats_ft_list])
weighted_quantiles = quantile_values * counts
aggregated[q_key] = weighted_quantiles.sum(axis=0) / total_count
```

mean、std、min、max 的合併公式正確（mean 依幀數加權，std 用平行變異數公式），分位數則不能這樣合併。每一回合手臂各自轉向自己的牌，例如 wrist_roll，有的回合停在 +40°、有的停在 -100°，每回合自己的 q99 差很多，平均之後遠小於所有幀的 q99。合併資料集（`dataset_tools.merge_datasets`）與 LeRobot 補分位數的 `scripts/augment_dataset_quantile_stats.py` 也都走 `aggregate_stats`，結果相同。

## 查證

| 來源                                                                                       | 內容                                                                                                                                                                                                                                                                                       |
| ------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| openpi `scripts/compute_norm_stats.py`、`src/openpi/shared/normalize.py`                   | 每個鍵一個 `RunningStats`，把資料集所有 batch 依序累積，最後用累積直方圖取 q01、q99：所有幀一起算，不分回合                                                                                                                                                                                |
| openpi `src/openpi/models/tokenizer.py`                                                    | state 切格子和 LeRobot 相同，也不截斷                                                                                                                                                                                                                                                      |
| LeRobot [#3801](https://github.com/huggingface/lerobot/pull/3801)（2026-06-14 開，未合併） | 「the mean of per-episode `q01` is not the global `q01`. Averaging pulls the distribution tails inward」；pi0、pi0.5「map `[q01, q99] -> [-1, 1]` without clipping」。協作者留言這個問題「caused me a lot of trouble while training pi05」。改法是合併各回合的直方圖，得到真正的全域分位數 |
| LeRobot [#3804](https://github.com/huggingface/lerobot/pull/3804)（2026-08-06 合併）       | 「aggregates per-episode quantile statistics using a weighted mean, which is mathematically incorrect for quantiles」。改法是保守的邊界：q01 取各回合 q01 的最小值、q99 取最大值，不再截掉資料，但範圍比資料的分位數寬                                                                     |
| PyPI                                                                                       | lerobot 0.6.0 是 2026-07-06、0.6.1 是 2026-08-03，之後沒有新版：#3804 還沒有發布                                                                                                                                                                                                           |

#3804 的作者原本說修正後實機「improved right-side Pi0.5 behavior」，後來更正：「Pi0.5 does not clamp its action output to `[-1, 1]` before unnormalization」，也承認「we cannot determine whether the improvement came from the action path, the state-tokenization path, or both」。所以目前沒有人用對照實驗量出它對成功率的影響。

LeRobot 把它當成 bug 修正，不是設計：兩個 PR 都說平均分位數在數學上不對，#3804 的維護者合併了修正。

## 對我們資料的影響

落在 LeRobot 存的 [q01, q99] 之外的比例，所有幀計算（`src/data/global_quantiles.py` 的輸出）：

| 資料集                        | 特徵   | shoulder_pan | shoulder_lift | elbow_flex | wrist_flex | wrist_roll | gripper |
| ----------------------------- | ------ | ------------ | ------------- | ---------- | ---------- | ---------- | ------- |
| tray07_twos（30K 的訓練資料） | state  | 24 %         | 24 %          | 24 %       | 12 %       | 29 %       | 10 %    |
|                               | action | 38 %         | 24 %          | 24 %       | 12 %       | 30 %       | 2 %     |
| tray07_twos_dart              | state  | 22 %         | 28 %          | 27 %       | 15 %       | 20 %       | 3 %     |
|                               | action | 37 %         | 29 %          | 29 %       | 19 %       | 31 %       | 2 %     |
| 任一資料集，所有幀的分位數    | 兩者   | 2 %          | 2 %           | 2 %        | 2 %        | 2 %        | 2 %     |

兩組分位數（state，度；gripper 0 到 100）：

| 資料集           | 算法                       | q01                                     | q99                                |
| ---------------- | -------------------------- | --------------------------------------- | ---------------------------------- |
| tray07_twos      | 各回合平均（LeRobot 存的） | -55.8, -75.9, -19.6, 11.7, -143.1, 11.3 | 6.8, 24.2, 74.3, 85.9, 1.1, 27.3   |
|                  | 所有幀                     | -55.9, -77.1, -57.1, 9.9, -145.2, 10.5  | 32.5, 49.8, 75.3, 93.4, 59.4, 27.3 |
| tray07_twos_dart | 各回合平均（LeRobot 存的） | -56.0, -74.4, -22.6, 13.0, -143.7, 11.6 | 6.3, 24.4, 72.5, 88.3, 0.8, 27.3   |
|                  | 所有幀                     | -56.2, -75.3, -60.3, 11.7, -146.5, 11.3 | 33.1, 50.1, 73.2, 94.2, 64.6, 27.3 |

差最多的是 shoulder_pan 與 wrist_roll 的 q99、elbow_flex 的 q01：牌擺在墊子哪裡、轉向哪邊，決定這幾個關節轉到哪裡，每回合不同。

wrist_roll 落在哪一格（tray07_twos_dart，用 LeRobot 的 `np.digitize` 算）：

| wrist_roll | 各回合平均的範圍（-143.7° 到 0.8°） | 所有幀的範圍（-146.5° 到 64.6°） |
| ---------- | ----------------------------------- | -------------------------------- |
| -50°       | 165                                 | 117                              |
| 10°        | 255                                 | 189                              |
| 30°        | 255                                 | 214                              |
| 60°        | 255                                 | 250                              |

pi0.5 30K 的 checkpoint 裡存的正規化統計值（`policy_preprocessor_step_3_normalizer_processor.safetensors`）和 tray07_twos 的 `meta/stats.json` 相同，它一直是用各回合平均的範圍讀 state。

## 修正

### 做法

`src/data/global_quantiles.py`：讀資料集的 `data/*.parquet`，用 `np.quantile` 算 state 與 action 所有幀的 q01、q10、q50、q90、q99，覆寫 `meta/stats.json` 裡這兩個特徵的分位數；mean、std、min、max 與影像的統計值不動。原檔留在旁邊，名為 `stats_episode_quantiles.json`，再跑一次結果相同。

openpi 用直方圖近似分位數，這裡用 `np.quantile` 的精確值；一個資料集約 30 萬幀，兩個特徵各 6 維，算一次幾秒。

### 為什麼改 `meta/stats.json`

LeRobot 0.6.1 的 `scripts/lerobot_train.py`：從 pretrained policy 開新的訓練時（`--policy.path` 或 `pretrained_path`，不是 `--resume`），正規化用的是資料集的 `dataset.meta.stats`，不是 checkpoint 裡存的統計值（約第 350 到 377 行，`preprocessor_overrides["normalizer_processor"]["stats"] = dataset.meta.stats`）。所以改寫訓練機上那份資料集的 `meta/stats.json`，訓練就用新的分位數；訓練出來的 checkpoint 把它存進自己的前處理，評估與推論自動用同一組，不必另外設定。

Hub 上的資料集保持 LeRobot 寫出來的樣子：別的工具讀到的仍是 LeRobot 的慣例，要用正確的分位數就在訓練時打開開關。

### 開關

`cloud/skypilot/train_pi05.yaml` 的 `GLOBAL_QUANTILES`，預設 `"0"`。設成 `1` 時，setup 在下載資料集之後執行 `src/data/global_quantiles.py`，log 印出改寫前後各維度落在範圍外的比例；model card 加一句說明。

### 驗證

| 項目                                                  | 結果                                                                                                                                          |
| ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| 單元測試 `tests/test_global_quantiles.py`             | 4 個通過：分位數等於所有幀的 `np.quantile`；其他統計值與影像不變、原檔保留；兩回合分得很開時，平均的範圍外超過 10 %、改寫後 2 %；跑第二次不變 |
| tray07_twos_dart 的 meta 與 data（22 MB）在本機改寫   | 範圍外從 15 到 37 % 降到 2 %；改寫後的值和合併檢查報告裡另外算出的所有幀分位數一致                                                            |
| `train_pi05.yaml` 的 setup 片段，以假的 HOME 實際執行 | 改寫成功、原檔保留；model card 的句子在裁不裁相機兩種情況下都正確                                                                             |
| 訓練機（2026-10-13 00:59，RunPod RTX PRO 6000）       | setup 的 log 印出 state 範圍外 22, 28, 27, 15, 20, 3 % → 2 %；action 37, 29, 29, 19, 31, 2 % → 2 %                                            |

## 對訓練的影響

pi0.5 30K 用各回合平均的範圍讀 state，從它接著訓練並換成所有幀的分位數，同一個手臂角度對應到不同的格子，例如 30° 的 wrist_roll 從 255 變成 214，它學過的對應有一部分要重學。這次的訓練（[tc-huang/pi05_mahjong_v1_tray07_twos_dart](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart)）同時換了資料（加推動）和分位數，從 30K 接著 20K 步，先看成功率有沒有明顯上升；效果有限，再考慮從 pi05_base 重新訓練。兩個改變的效果混在一起，要分開得另外做對照。

ACT 用 mean、std 正規化（`MEAN_STD`），這兩個值的合併公式正確，ACT 的結果不受這個問題影響。

## 來源

- openpi 原始碼（GitHub main）：`scripts/compute_norm_stats.py`、`src/openpi/shared/normalize.py`、`src/openpi/models/tokenizer.py`，第 1 級；以 WebFetch 讀取，內容經摘要模型轉述。
- LeRobot 0.6.1 原始碼（本機 `.venv`）：`datasets/compute_stats.py`、`datasets/dataset_tools.py`、`scripts/augment_dataset_quantile_stats.py`、`scripts/lerobot_train.py`、`policies/pi05/processor_pi05.py`、`processor/normalize_processor.py`，第 1 級。
- LeRobot PR [#3801](https://github.com/huggingface/lerobot/pull/3801)、[#3804](https://github.com/huggingface/lerobot/pull/3804)，第 2 級；引文是頁面原文，經 WebFetch 讀取。
- PyPI 的 lerobot 發布日期（`https://pypi.org/pypi/lerobot/json`），第 1 級。
