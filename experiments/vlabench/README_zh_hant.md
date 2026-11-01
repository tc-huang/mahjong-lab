# VLABench 實驗

[English](README.md) | 繁體中文

[VLABench](https://github.com/OpenMOSS/VLABench) 是別人的 benchmark，本身就有麻將任務：`select_mahjong` 從一排牌裡挑出指定的牌，`select_unique_type_mahjong` 挑出花色唯一的那張。這裡拿它當麻將實驗的外部檢驗：官方 pi0.5 在這些任務上是否達到 model card 寫的成功率？同一套訓練方式只給麻將資料，結果又如何？程式碼在 `src/vlabench/`、`scripts/vlabench/` 與 `archive/cloud/skypilot/vlabench_*.yaml`，麻將環境的程式都不依賴它。

這幾份紀錄裡的 **「作者」** 一律是指 VLABench 的作者：做這個 benchmark 的團隊（[OpenMOSS/VLABench](https://github.com/OpenMOSS/VLABench)，arXiv 2412.18194），也是 Hugging Face 上 `VLABench/*` checkpoint 與資料集的發布者。所謂作者的流程、設定與 evaluator，指的是他們的 model card 和 openpi fork（[Shiduo-zh/openpi](https://github.com/Shiduo-zh/openpi)）用的那一套；評測流程的組成寫在[復現紀錄](pi05_reproduce_zh_hant.md)裡。

## 紀錄

| 紀錄                                                       | 日期       | 內容                                                                       |
| ---------------------------------------------------------- | ---------- | -------------------------------------------------------------------------- |
| [復現官方 pi0.5](pi05_reproduce_zh_hant.md)                | 2026-10-09 | 用作者的流程評估官方 checkpoint 的五格麻將任務、失敗分析、其他模型的成功率 |
| [官方微調資料集](dataset_zh_hant.md)                       | 2026-10-09 | 瀏覽 500 個麻將回合、為什麼只有 14 種牌、`play_mahjong` 沒有資料           |
| [只用麻將資料微調 pi0.5](pi05_mahjong_finetune_zh_hant.md) | 2026-10-09 | 用 LeRobot 照作者設定只訓練麻將回合、評估結果、手腕為什麼會翻轉            |

## 結果

用作者的 evaluator 在官方固定 episodes 上評估的成功率，括號內是成功數 / 計入的回合數（VLABench 會把 crash 的回合拿掉）。

| 模型                                                               | Track 1          | Track 2          | Track 3         | Track 4         | Track 6         | 紀錄                                     |
| ------------------------------------------------------------------ | ---------------- | ---------------- | --------------- | --------------- | --------------- | ---------------------------------------- |
| `VLABench/pi05-primitive-10task`，model card                       | 0.38             | 0.27             | 0               | 0.205           | 0.217           |                                          |
| `VLABench/pi05-primitive-10task`，在這裡重跑                       | 0.289（13 / 45） | 0.261（12 / 46） | 0.051（2 / 39） | 0.111（5 / 45） | 0.130（6 / 46） | [復現](pi05_reproduce_zh_hant.md)        |
| 在這裡只用麻將回合微調的 pi0.5（`tc-huang/pi05_vlabench_mahjong`） | 0.023（1 / 43）  | 0.020（1 / 49）  | 0.020（1 / 49） | 沒跑            | 沒跑            | [微調](pi05_mahjong_finetune_zh_hant.md) |

Track 1、2、4、6 是 `select_mahjong`，track 3 是 `select_unique_type_mahjong`。重跑的結果在抽樣誤差內和 model card 一致（五格合併 0.172 對 0.216，p = 0.25）。

## 發現

- **27 種數牌只出現 14 種**，訓練資料和五個評測 track 都一樣：`select_mahjong` 的 seen 與 unseen 都取 `MAHJONGS[::2]`，所以對麻將來說，`track_2_cross_category` 沒有測到任何沒看過的牌（[資料集](dataset_zh_hant.md#為什麼只有-14-種牌)）。
- **組合任務 `play_mahjong` 沒有官方資料**（[資料集](dataset_zh_hant.md#組合任務-play_mahjong-沒有官方資料)）。
- **資料集的 episode 表除了第一個回合都是錯的**，LeRobot 的 sampler 會讀到別的回合的幀；`scripts/vlabench/finetune_dataset.py` 會重建它（[微調](pi05_mahjong_finetune_zh_hant.md#官方資料集的-episode-表有錯)）。
- **作者的 `DeltaActions` 沒有處理 Euler 角的 ±π 交界**，所以 roll 的訓練目標是雙峰的，分別在 0 和 ±2π 附近；只用麻將資料訓練的模型有 11.6% 的 chunk 預測在兩峰之間，手腕因此翻轉。官方 checkpoint 是否也有這個問題還不知道（[微調](pi05_mahjong_finetune_zh_hant.md#原因roll-的-delta-是雙峰的)）。

## 新增與修改的檔案

| 檔案                                                                         | 內容                                                                                               |
| ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `archive/cloud/skypilot/vlabench_eval.yaml`                                  | 評測 task                                                                                          |
| `archive/cloud/skypilot/README.md`、`README_zh_hant.md`                      | 新增「VLABench 評測」一節                                                                          |
| `scripts/vlabench/mahjong_episodes.py`                                       | 列出官方資料集的麻將回合，下載指定回合的影片                                                       |
| `experiments/vlabench/*.md`                                                  | 這幾份紀錄                                                                                         |
| `experiments/vlabench/mahjong_episodes.md`                                   | 腳本產生的麻將回合清單                                                                             |
| `experiments/vlabench/results/...`                                           | 這次評測的小型結果檔                                                                               |
| `cloud/jobs/train_pi05.yaml`                                                 | 新增 `HUB_PRIVATE` 與 Gemma `NOTICE`；`VLABENCH_TASK` 也是加在這裡，之後移到 `vlabench_train.yaml` |
| `archive/cloud/skypilot/vlabench_train.yaml`                                 | 照作者設定訓練                                                                                     |
| `scripts/vlabench/finetune_dataset.py`                                       | 建麻將子集的本機 LeRobot 資料集，修正 episode 表，換上作者的 stats                                 |
| `src/models/openpi_processors.py`、`tests/test_openpi_processors.py`         | openpi 的 prompt 格式與影像增強，以 LeRobot processor step 實作                                    |
| `src/vlabench/openpi_server.py`                                              | 以 openpi 的 websocket 協定服務 LeRobot checkpoint，給作者的 `eval.py` 用                          |
| `scripts/vlabench/roll_wrap.py`、`experiments/vlabench/results/roll_wrap.md` | 依任務統計 delta 跨過 ±π 的比例，與產生的表                                                        |
| `scripts/vlabench/compare_runs.py`                                           | 比較評估結果，畫同一回合的並排影格                                                                 |
| `src/vlabench/open_loop.py`                                                  | 以評估用的同一個 `Policy`，在訓練回合上做 open-loop 檢查                                           |
| `archive/cloud/skypilot/vlabench_eval.yaml`                                  | 新增 `LEROBOT_POLICY`、`LEROBOT_REVISION`；import 檢查移到 assets 之後；清掉權重檔的 page cache    |
| `experiments/vlabench/results/pi05_vlabench_mahjong_...`                     | 這次評估的小型結果檔                                                                               |
