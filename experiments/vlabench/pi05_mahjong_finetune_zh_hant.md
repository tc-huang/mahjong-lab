# 2026-10-09：只用麻將資料微調 pi0.5（LeRobot）

[English](pi05_mahjong_finetune.md) | 繁體中文

目標：從 `pi05_base` 出發，**只用官方資料集的麻將回合**訓練 pi0.5，訓練設定盡量和 VLABench 作者 openpi 的 `pi05_ft_vlabench_primitive` 一樣，之後只在麻將任務上評測。和作者的差別刻意只留一個：資料從十個任務換成只有麻將。所以結果不該期待和 model card 一樣；它回答的是「同一套訓練方法，只給麻將資料，會怎樣」。

訓練用 LeRobot 0.6.1，不用作者的 openpi fork：之後要接 repo 裡 LeRobot 的評測與分析工具。流程是 [`archive/cloud/skypilot/vlabench_train.yaml`](../../archive/cloud/skypilot/vlabench_train.yaml) 加上 `VLABENCH_TASK=mahjong`，用法見 [skypilot](../../archive/cloud/skypilot/README_zh_hant.md#用-vlabench-的資料訓練-pi05)。這次訓練當時用的是 `cloud/jobs/train_pi05.yaml` 的 `VLABENCH_TASK`，步驟相同，之後才拆成獨立的 task。

## 設定與理由

作者的設定來自 fork（`788ef1f`）的 `src/openpi/training/config.py`、`transforms.py`、`models/model.py`、`policies/vlabench_policy.py`，以及 checkpoint `VLABench/pi05-primitive-10task@f658a8b` 的 model card 與 `norm_stats.json`。

| 項目          | 作者（openpi）                                                                                                                  | 這次（LeRobot）                                                                                                                                                                     | 理由與驗證                                                                                                                                                                                                                                                                                       |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 起始權重      | openpi 的 `pi05_base`（JAX）                                                                                                    | `lerobot/pi05_base`                                                                                                                                                                 | LeRobot 官方轉成 PyTorch 的同一份權重                                                                                                                                                                                                                                                            |
| 資料          | `vlabench/vlabench_ft_primitive`：十個任務、5,000 回合                                                                          | [`VLABench/vlabench_primitive_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_primitive_ft_lerobot_video)@`9846a2f` 的麻將回合：500 回合、55,706 幀、14 種指令 | 作者上傳的同一份資料，480 × 480、原始指令。不用 `lerobot/vlabench_unified`：它把影像縮成 224，又在指令前加了 `primitive: `，和作者的輸入不同                                                                                                                                                     |
| 相機          | `image`、`second_image`、`wrist_image` 依序放進 `base_0_rgb`、`left_wrist_0_rgb`、`right_wrist_0_rgb`，`resize_with_pad` 到 224 | 同樣三個相機、同樣順序，PI05 內部 `resize_with_pad` 到 224                                                                                                                          |                                                                                                                                                                                                                                                                                                  |
| Prompt        | `discrete_state_input=False`：只有指令，`<bos>` + 指令 + `\n`                                                                   | 自訂的 `OpenpiPromptProcessorStep`，取代 LeRobot 把離散化 state 寫進 prompt 的那一步                                                                                                | LeRobot 的 pi05 一律把 state 寫進 prompt，不能關。Token ids 和 openpi 的 sentencepiece 逐一比對相同                                                                                                                                                                                              |
| State         | 不輸入模型（pi0.5 沒有 state token，prompt 也不放），只用來換算 delta action                                                    | 同                                                                                                                                                                                  |                                                                                                                                                                                                                                                                                                  |
| Action        | 7 維；前 6 維減掉當下 state 變成 delta，gripper 維持絕對值；一次預測 10 步（`action_horizon=10`）                               | `use_relative_actions=true`，`relative_exclude_joints=[gripper]`；`chunk_size=10`                                                                                                   | 用原始資料自己算的 delta 加 normalization，和模型收到的 batch 比對，最大差 5e-6                                                                                                                                                                                                                  |
| Normalization | Quantile（q01、q99），stats 是十個任務、delta action 的                                                                         | 直接用 checkpoint 的 `norm_stats.json`                                                                                                                                              | 資料集自帶的 stats 沒有 quantile；LeRobot 開 relative action 時也不會重算 action 的 stats，會拿絕對值的 stats 去 normalize delta                                                                                                                                                                 |
| 影像增強      | augmax：前鏡頭隨機裁 95% 再縮回、旋轉 ±5°；三個相機都做 `ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)`             | 自訂的 `OpenpiAugmentProcessorStep`，照 augmax 0.4.1 原始碼重寫                                                                                                                     | 照實際行為而不是參數名：ColorJitter 預設只有 50% 機率套用、色相預設 ±0.1；augmax 0.4.1 算了飽和度卻沒寫回去，所以飽和度其實不變。`second_image` 放在 `left_wrist` 這格，key 含 wrist，只做顏色。和 augmax 比對：亮度、對比、HSV 誤差 3e-7 內，旋轉 6e-6 內。只在帶 action 的 batch（訓練）上套用 |
| 凍結          | `--use-stop-gradient`（model card 寫 stop-gradient enabled）：prefix 的 embedding 不回傳梯度，SigLIP 與詞嵌入都不更新           | `freeze_vision_encoder=true`                                                                                                                                                        | 詞嵌入在這裡仍會更新，見下方差異。Stop-gradient 是 CLI 參數開的，鎖定 commit 的 config 沒寫，這是依 model card 推論                                                                                                                                                                              |
| 優化器        | AdamW，β = (0.9, 0.95)，eps 1e-8，weight decay 1e-10，梯度裁到 1.0                                                              | 同；weight decay 從 LeRobot 預設的 0.01 改成 1e-10                                                                                                                                  |                                                                                                                                                                                                                                                                                                  |
| 學習率        | 峰值 2.5e-5；warmup 1,000 步；cosine 在 30,000 步降到 2.5e-6                                                                    | 同樣的參數；步數少於 30,000 時，LeRobot 會把 warmup 與 decay 等比縮放（5,800 步時 warmup 193）                                                                                      | 縮放後曲線形狀相同                                                                                                                                                                                                                                                                               |
| Batch 與步數  | 32 × 30,000 步 = 96 萬個樣本（8 張 H100）；麻將佔 9.7%，約 9.3 萬個                                                             | 16 × 5,800 步 = 9.28 萬個樣本（1 張 RTX PRO 6000）                                                                                                                                  | 對齊**麻將樣本數**（約 1.7 個 epoch）。照搬 30,000 步會把 500 回合看 17 次，容易 overfit。單卡放不下 batch 32（之前試過 compile 後的 backward 會 OOM），兩張卡的方案沒採用                                                                                                                       |
| 精度          | `Pi0Config.dtype="bfloat16"`                                                                                                    | float32                                                                                                                                                                             | 這個 repo 先前發現 LeRobot 0.6.1 用 bf16 時，Gemma 與 action expert 的權重存成 bf16，會吃掉大部分 AdamW 更新（[experiments/mahjong](../mahjong/v0_eval_reach_random_1k_zh_hant.md#2026-10-05pi05-跑-reachrandom1000-回合)）                                                                      |
| EMA           | `ema_decay=0.99`                                                                                                                | 無                                                                                                                                                                                  | LeRobot 0.6.1 沒有 EMA                                                                                                                                                                                                                                                                           |
| Prompt 長度   | 補到 200 個 token                                                                                                               | 補到 80                                                                                                                                                                             | 補的部分被 mask 掉，不影響輸出；只省計算                                                                                                                                                                                                                                                         |
| 推論          | `replan_steps=5`                                                                                                                | `n_action_steps=5`                                                                                                                                                                  | 只影響評測                                                                                                                                                                                                                                                                                       |

## 和作者設定仍有的差異

依影響大小排列，都還沒量過影響：

1. **只用麻將資料**：實驗本身的設計。作者十個任務一起練，其他任務的資料對麻將可能有幫助，也可能有干擾。
2. **Batch 16 對 32**：樣本數對齊，但更新次數多一倍、每步梯度的雜訊較大。
3. **精度**：openpi 用 bf16 計算（參數精度沒有確認），這裡全程 fp32。
4. **沒有 EMA**：步數不多、最後學習率很低，影響應該不大。
5. **詞嵌入會更新**：作者的 stop-gradient 也擋住詞嵌入，LeRobot 的 `freeze_vision_encoder` 只凍結 SigLIP。
6. **Cosine 的起點**：optax 從 warmup 結束後才開始衰減，LeRobot 從第 0 步算起，曲線略有不同。
7. **影像格式**：作者實際訓練讀的是影片還是圖片不確定；這次是資料集裡的 AV1 影片。

## 官方資料集的 episode 表有錯

`VLABench/vlabench_primitive_ft_lerobot_video`@`9846a2f` 的 `meta/episodes` 裡，`dataset_from_index`、`dataset_to_index` 與 `data/chunk_index`、`data/file_index`，5,000 回合中只有 episode 0 和 frame 表格對得上（data 檔案位置只有 21% 對）。每回合的長度是對的；影片也是對的：抽查 24 回合 × 3 個相機共 72 支，影片幀數都等於該回合在 frame 表格裡的幀數。

LeRobot 的 sampler 依 episode 表的範圍取幀，所以直接拿這份資料訓練，會讀到別的回合的 state 與 action。`scripts/vlabench/finetune_dataset.py` 從 frame 表格重建這四欄。線上 visualizer 是否受影響（[mahjong_episodes.md](mahjong_episodes.md) 的連結）還沒確認。

## 驗證

- `tests/test_openpi_processors.py`：prompt、影像增強只在訓練時套用、只有指定相機做幾何變換、HSV 來回轉換、亮度與對比公式、存檔後依 class path 載回。
- 和 augmax 0.4.1（openpi `uv.lock` 鎖的版本，wheel 的 sha256 相同）實際比對，見上表。
- 本機 smoke test：本機沒有 `pi05_base` 的權重（16.6 GB），改用同樣大小、隨機權重的 pi05 存成 checkpoint 當替身，套上 yaml 裡同一段 processor 修改，經 `scripts/train_lerobot.sh` 在 MPS 上跑 `lerobot-train` 2 步：通過。再掛 hook 存下模型收到的 batch，逐項核對 prompt、delta action、normalization、gripper、影像增強。

## 執行紀錄

| 時間（UTC+8）  | 項目                         | 結果                                                                                                                                                   |
| -------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 15:10 到 15:12 | 開叢集                       | 澳洲沒有 RTX PRO 6000，SkyPilot 換到加拿大                                                                                                             |
| 15:12 到 15:19 | setup                        | 建好資料集：500 回合、55,706 幀；processor 依序為 rename、batch、relative、normalize、openpi prompt、tokenizer、device、openpi augment                 |
| 15:21 到 15:25 | 50 步 smoke test             | 通過。第一步含 compile 約 2 分鐘，之後 1.68 秒/步；存 checkpoint 正常                                                                                  |
| 15:25          | 推卡片                       | [tc-huang/pi05_vlabench_mahjong](https://huggingface.co/tc-huang/pi05_vlabench_mahjong) 建立為公開 repo，有 `README.md`（`license: gemma`）與 `NOTICE` |
| 15:28 到 15:30 | 正式訓練開始（`--no-setup`） | 跳過 setup；compile 約 2 分鐘                                                                                                                          |
| 15:30 到 18:17 | 5,800 步                     | 2 小時 47 分 8 秒，平均 1.73 秒/步（含 compile 與存 checkpoint）；loss 從 1.83 降到 0.31                                                               |
| 16:52 到 16:55 | `step-002900` 上傳           | 訓練中背景上傳，16.6 GB 的權重約 3 分鐘                                                                                                                |
| 18:17 到 18:20 | `step-005800` 與 `main` 上傳 | 完成；`main` 是第 5,800 步                                                                                                                             |
| 18:32          | 叢集自動關機                 | 閒置 10 分鐘後 `down`；18:26 用 ssh 抓紀錄，讓閒置計時重新開始                                                                                         |

## 機器與資源需求

| 項目                | 值                                                                                                                                                                            |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 機器                | RunPod `1x_RTXPRO6000_SECURE`，加拿大（CA-MTL），$2.49/小時                                                                                                                   |
| GPU                 | NVIDIA RTX PRO 6000 Blackwell Server Edition，97,887 MiB，driver 595.91.07                                                                                                    |
| 分到的 CPU 與記憶體 | 14 vCPU、125 GB（SkyPilot 列出的規格；容器裡 `nproc` 與 `free` 顯示的是整台主機的 224 核、1.7 TB）                                                                            |
| GPU 記憶體          | 訓練全程穩定在 95.0 到 95.7 GB（峰值 95,744 MiB），只剩約 2 GB。ReachRandom 同樣 batch 16 是 72 GB：這次多一個相機，每個樣本多 256 個影像 token。輸入形狀固定，峰值不會再往上 |
| GPU 使用率          | 每 30 秒取樣的平均 93%（含開頭載入與結尾上傳）                                                                                                                                |
| 每步時間            | 1.66 到 1.69 秒（`updt_s`）；讀資料 0.02 秒（`data_s`），480 × 480 的 AV1 影片解碼與影像增強都不是瓶頸。第 3,600 步那段 2.2 秒，時間上對應 `step-002900` 的背景上傳           |
| 磁碟                | 400 GB 中用了 144 GB：資料集 1.3 GB、`pi05_base` 14 GB、每個 checkpoint 37 GB（權重加 fp32 的 AdamW 狀態；smoke test、2,900、5,800 各一個），其餘是 uv 環境                   |
| 主機記憶體          | 沒有記錄峰值；結束時用了 158 GB（主機總用量，不只這個 pod）                                                                                                                   |

## Loss

每 200 步的平均（LeRobot 的 log，`lr` 也是這 200 步的平均，所以第 200 步因 warmup 是 1.3e-5）：

| 步數  | loss  | grad norm | lr     |     | 步數  | loss  | grad norm | lr     |
| ----- | ----- | --------- | ------ | --- | ----- | ----- | --------- | ------ |
| 200   | 1.834 | 10.14     | 1.3e-5 |     | 3,000 | 0.444 | 3.05      | 1.4e-5 |
| 400   | 0.767 | 5.45      | 2.5e-5 |     | 3,200 | 0.390 | 2.94      | 1.3e-5 |
| 600   | 0.740 | 5.43      | 2.5e-5 |     | 3,400 | 0.418 | 3.11      | 1.1e-5 |
| 800   | 0.653 | 5.93      | 2.4e-5 |     | 3,600 | 0.391 | 2.78      | 1.0e-5 |
| 1,000 | 0.722 | 5.12      | 2.4e-5 |     | 3,800 | 0.381 | 2.91      | 9.0e-6 |
| 1,200 | 0.577 | 3.40      | 2.3e-5 |     | 4,000 | 0.351 | 2.80      | 8.0e-6 |
| 1,400 | 0.529 | 4.30      | 2.2e-5 |     | 4,200 | 0.336 | 2.71      | 6.9e-6 |
| 1,600 | 0.484 | 3.30      | 2.1e-5 |     | 4,400 | 0.353 | 2.67      | 6.0e-6 |
| 1,800 | 0.455 | 4.09      | 2.1e-5 |     | 4,600 | 0.385 | 2.97      | 5.2e-6 |
| 2,000 | 0.463 | 2.98      | 2.0e-5 |     | 4,800 | 0.318 | 3.01      | 4.4e-6 |
| 2,200 | 0.487 | 3.62      | 1.8e-5 |     | 5,000 | 0.318 | 3.06      | 3.8e-6 |
| 2,400 | 0.448 | 2.78      | 1.7e-5 |     | 5,200 | 0.320 | 3.01      | 3.3e-6 |
| 2,600 | 0.406 | 3.08      | 1.6e-5 |     | 5,400 | 0.302 | 2.86      | 2.9e-6 |
| 2,800 | 0.387 | 3.23      | 1.5e-5 |     | 5,600 | 0.310 | 2.78      | 2.7e-6 |
|       |       |           |        |     | 5,800 | 0.314 | 3.14      | 2.5e-6 |

最後 1,000 步大致持平在 0.30 到 0.32。Loss 是 flow matching 在 normalize 後 delta action 上的誤差，和其他資料或其他 normalization 的 loss 不能直接比；好壞要看評測。

## 評估

用作者的 evaluator 與官方固定 episodes 評估 `main`（`2f4e82f`），和上午官方 checkpoint 用的是同一套（見[復現紀錄](pi05_reproduce_zh_hant.md)）：`archive/cloud/skypilot/vlabench_eval.yaml` 加上 `LEROBOT_POLICY`，由 `src/vlabench/openpi_server.py` 以 openpi 的 websocket 協定服務 LeRobot checkpoint，`eval.py`、`Evaluator`、episode 都不變，所以數字可以直接比。依指示只跑前三格，track 4、6 沒跑。

| Track                     | Task                         | 這次 SR（成功 / 計入） | Wilson 95%     | Crash | 官方 checkpoint（上午重跑） |
| ------------------------- | ---------------------------- | ---------------------- | -------------- | ----- | --------------------------- |
| `track_1_in_distribution` | `select_mahjong`             | 0.023（1 / 43）        | 0.004 到 0.121 | 7     | 0.289（13 / 45）            |
| `track_2_cross_category`  | `select_mahjong`             | 0.020（1 / 49）        | 0.004 到 0.107 | 1     | 0.261（12 / 46）            |
| `track_3_common_sense`    | `select_unique_type_mahjong` | 0.020（1 / 49）        | 0.004 到 0.107 | 1     | 0.051（2 / 39）             |

| Track   | 模型 | intention score 平均 | progress ≥ 0.5 的回合 | 平均步數 |
| ------- | ---- | -------------------- | --------------------- | -------- |
| track 1 | 官方 | 0.71                 | 20 / 45               | 170      |
| track 1 | 這次 | 0.30                 | 4 / 43                | 198      |
| track 2 | 官方 | 0.70                 | 16 / 46               | 175      |
| track 2 | 這次 | 0.37                 | 3 / 49                | 197      |
| track 3 | 官方 | 0.54                 | 9 / 39                | 193      |
| track 3 | 這次 | 0.29                 | 4 / 49                | 200      |

**結論：只用麻將資料、照作者設定訓練的模型，成功率約 2%，遠低於官方十個任務一起練的 26% 到 29%。** 多數回合連夾起牌都沒做到（progress 0），靠近正確目標的比例（intention）也只有官方的一半左右。結果檔複製在 [results/pi05_vlabench_mahjong_20261009_110847](results/pi05_vlabench_mahjong_20261009_110847/)；影片只留在本機 `outputs/`。

### 先排除 pipeline 的錯

- 開評估前，在 pod 上拿一個訓練回合（episode 474，「Pick up the mahjong of 4 sou」，每 10 幀一次，共 10 個 chunk）的畫面餵 server，和示範的 action 比：10 步 chunk 的位置平均誤差 1.12 cm（原地不動是 2.76 cm），gripper 開合 100% 一致。Server 端的前後處理和訓練一致。這也是臨時腳本量的，邏輯已併入 `src/vlabench/open_loop.py`。
- Client 端（state、相機、prompt、action 怎麼執行）是作者自己的 `eval.py`，和官方 checkpoint 用的完全相同。
- 作者 config 用的 `AbsoluteActions` 不把 euler 角包回 [-π, π)（會包的是另一個 `RLDSAbsoluteActions`），和 LeRobot 的 `AbsoluteActionsProcessorStep` 相同。

### 失敗的樣子：手腕突然翻轉

同一個 episode 並排看（track 1 的 episode 0 與 12，官方成功、這次失敗）：前段兩者幾乎一樣，手臂下到牌列、對準目標；約第 60 步之後，這次的手臂突然大幅翻轉、手肘反折、甩到一旁，回不來。

### 原因：roll 的 delta 是雙峰的

一步一步看：

1. **角度的表示法。** VLABench 的 state 與 action 用 extrinsic xyz euler 角，每個角限制在 (-π, π]。±π 是圓上同一個位置，數字卻在那裡從 +3.14 跳到 -3.14。夾麻將時夾爪朝下，roll 正好在這條接縫上：麻將回合 100% 的 state，roll 都在 ±π 的 0.3 rad 內。
2. **Delta 讓同一個動作有兩種答案。** 作者的 `DeltaActions` 把訓練目標定成 action 的角度減掉當下 state 的角度，沒處理接縫。state 的 roll 是 +3.12、下一步 +3.13 時，目標是 +0.01；state 是 +3.13、下一步 -3.12（只轉了 0.03 rad，但跨過接縫）時，目標是 -6.25。兩者的手腕幾乎一樣，答案卻一個是 0、一個是 -2π。
3. **模型無從分辨。** 是哪一種，取決於 state 落在接縫的哪一邊，差別只有百分之幾 rad。這個設定的 pi0.5 又不吃 state（`discrete_state_input=False`，state 只用來換算 delta），所以對模型來說這是真正的隨機，只能學成「約 68% 是 0、32% 是 ±2π」的分布。
4. **Normalization 讓目標變成分開的尖峰。** 作者的 stats 裡 roll delta 的 q01、q99 是 ±6.28，正規化後 0 對到 0、±2π 對到 ±1，中間沒有任何資料。真正有意義的小轉動（0.03 rad）正規化後只剩 0.005，解析度也被吃掉了。
5. **Flow matching 的取樣會掉在峰和峰之間。** pi0.5 的 action head 從高斯雜訊出發，沿著學到的速度場走 10 步到目標分布。速度場若完美，每個樣本會落在某個峰上；落在哪個峰都沒關係，因為 0 與 ±2π 加回 state 後是同一個姿態。但學到的速度場是平滑的近似，分界附近的樣本會停在中間，例如 delta = -3.1：加回 state 是 0.03，等於叫手腕繞 x 軸轉半圈。
6. **一次就可能翻轉，而且翻了回不來。** 作者的 client 把 euler 角轉成 quaternion 交給 IK；姿態差半圈時，IK 算出的關節角度大幅跳動，手臂整個翻過去，常把牌撞散。評估每 5 步重新規劃，一回合約 40 個 chunk，碰到一次就可能失敗；翻過去之後是訓練資料沒有的姿態，之後的預測更不可靠。

**資料裡有多少跳號**（`scripts/vlabench/roll_wrap.py`，全文見 [results/roll_wrap.md](results/roll_wrap.md)）：10 步 chunk 中，有角度的 delta 超過 π 的比例：

| 任務                  | Roll      | Pitch | Yaw       | State 的 roll 在 ±π 的 0.3 rad 內 |
| --------------------- | --------- | ----- | --------- | --------------------------------- |
| select_poker          | 58.8%     | 0%    | 0%        | 100%                              |
| **select_mahjong**    | **46.1%** | 0%    | **22.2%** | 100%                              |
| select_painting       | 42.1%     | 0%    | 0%        | 100%                              |
| select_chemistry_tube | 36.3%     | 0%    | 12.8%     | 100%                              |
| select_book           | 36.3%     | 0%    | 0.4%      | 69.2%                             |
| select_fruit          | 33.3%     | 0%    | 14.6%     | 100%                              |
| select_toy            | 32.0%     | 0%    | 0%        | 100%                              |
| select_drink          | 26.8%     | 0%    | 1.8%      | 58.1%                             |
| insert_flower         | 17.2%     | 0%    | 6.0%      | 70.1%                             |
| add_condiment         | 3.6%      | 0%    | 1.0%      | 19.7%                             |
| 全部                  | 29.7%     | 0%    | 6.1%      | 78.5%                             |

麻將的 yaw 也有 22.2% 的 chunk 跨過接縫，是第二個雙峰的角度；pitch 不受影響。

**模型的 roll 落在哪裡**（評估結束後在同一台 pod 上量，24 個「Pick up the mahjong of 4 sou」訓練回合，每 5 幀推論一次，共 502 個 chunk）：

|      | 接近 0（< 0.5 rad） | 接近 ±2π（同一姿態） | 介於中間（另一個姿態） | 至少一步介於中間的 chunk |
| ---- | ------------------- | -------------------- | ---------------------- | ------------------------ |
| 示範 | 68.1%               | 31.9%                | 0%                     | 0%                       |
| 模型 | 66.5%               | 29.8%                | 3.6%                   | 11.6%                    |

模型抓到了兩個峰的比例，但有 3.6% 的步、11.6% 的 chunk 落在中間，而示範從不落在中間；這還是訓練過的畫面。Roll 是乾淨的指標：示範的 roll 在一個 chunk 內從不轉超過 0.5 rad，所以落在中間一定是另一個姿態。Yaw 不行：示範的 yaw 在一個 chunk 內本來就可能轉超過 0.5 rad（對齊牌），落在中間未必是錯。

這組數字是評估結束後用一支臨時腳本量的；同樣的邏輯整理成 `src/vlabench/open_loop.py`（另加 pitch、yaw 與以圓周距離算的角度誤差），但**這支整理後的腳本還沒在真正的 checkpoint 上跑過**，見[問題與未解的疑問](#問題與未解的疑問)。

官方 checkpoint 吃同樣的雙峰資料卻沒這麼嚴重；可能是訓練量（30,000 步、batch 32，十個任務都有這種跳號可學）與 EMA，還沒驗證。

**可能的修法**（還沒做）：訓練時把 roll、pitch、yaw 的 delta 包回 (-π, π]。推論時加回 state 後是同一個姿態，IK 不受影響；但這偏離作者的設定。作者自己的 fork 在另一條資料路線（`RLDSDeltaActions`、`RLDSAbsoluteActions`）有做這件事，`pi05_ft_vlabench_primitive` 用的 `DeltaActions` 沒有。

### 評估過程的問題與修正

| 問題                                                                     | 原因                                                                                                                                                          | 修正                                                                                                                                    |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| setup 失敗：`FileNotFoundError: .../assets/obj/meshes/containers/basket` | `vlabench_eval.yaml` 在下載 assets 之前就 import `VLABench.tasks`，而它 import 時會列出 assets 的目錄；上午的叢集應是先下載過 assets 才加這個檢查，所以沒遇到 | 把 import 檢查移到下載 assets 之後                                                                                                      |
| server 啟動失敗：PaliGemma tokenizer 401                                 | LeRobot 的 pi0.5 要載入 gated 的 `google/paligemma-3b-pt-224` tokenizer；評估 task 原本不需要 secret                                                          | 用 LeRobot checkpoint 時另外傳 `--secret HF_TOKEN`                                                                                      |
| 第一次正式評估被 Ray 以記憶體不足殺掉                                    | 我同時在 pod 上跑檢查程式，又載入一份模型；pod 上限 50 GB                                                                                                     | 檢查與評估分開跑                                                                                                                        |
| 第二次（5 格同時）又被殺：45.8 / 46.6 GB                                 | Server 6.4 GB、5 個 `eval.py` 各 3.5 到 4.7 GB，加上 16.6 GB 權重檔的 page cache（Ray 會算進去）                                                              | 改成 3 格同時；跑起來後用 `posix_fadvise(DONTNEED)` 清掉權重檔的快取，40 GB 降到 24 GB。`vlabench_eval.yaml` 之後在 server 起來後自動清 |
| 跳過 track 4、6                                                          | 依指示                                                                                                                                                        | 在 pod 上用一個 loop 在它們的 `eval.py` 一啟動就結束它；job 因此標 `FAILED`，前三格的結果不受影響                                       |

### 評估的機器與時間

| 項目   | 值                                                                                        |
| ------ | ----------------------------------------------------------------------------------------- |
| 機器   | RunPod A40（48 GB），加拿大，$0.49/小時；pod 記憶體上限 50 GB                             |
| Server | GPU 記憶體約 16.3 GB（fp32）；每次推論約 0.5 秒（暖機第一次 0.8 到 1.0 秒，不必 compile） |
| 每回合 | 3 格同時跑時約 73 秒                                                                      |
| 時間   | 18:28 開機；19:08 到 20:11 前三格；20:21 跑完 roll 檢查後 `sky down`                      |

## 費用

| 項目                           | 時間                                                                                                | 費用    |
| ------------------------------ | --------------------------------------------------------------------------------------------------- | ------- |
| 訓練：RTX PRO 6000，$2.49/小時 | 15:12 到 18:32，約 3.3 小時（setup 7 分鐘、smoke test 4 分鐘、訓練 2.8 小時、上傳與閒置約 20 分鐘） | 約 $8.3 |
| 評估：A40，$0.49/小時          | 18:28 到 20:21，約 1.9 小時（含兩次 setup 與兩次記憶體不足）                                        | 約 $0.9 |
| 合計                           |                                                                                                     | 約 $9.2 |

## 重現

全部在 repository 根目錄執行。`launch.sh` 要 `WANDB_API_KEY` 與 `HF_TOKEN`（帳號要接受 PaliGemma 的授權；訓練要能寫 `HUB_REPO`）。

**1. 訓練**（RTX PRO 6000，約 3 小時，約 $8）

```sh
# smoke test: 50 steps, push only the card
archive/cloud/skypilot/launch.sh -c pi05-vlabench -i 10 --down archive/cloud/skypilot/vlabench_train.yaml \
  --env VLABENCH_TASK=mahjong --env DATASET=vlabench_mahjong \
  --env TRAIN_ARGS="--steps=50 --save_freq=50" \
  --env HUB_REPO=tc-huang/pi05_vlabench_mahjong --env HUB_PRIVATE=0 --env HUB_UPLOAD_CKPTS=0
# full run on the same cluster, skipping setup
archive/cloud/skypilot/launch.sh -c pi05-vlabench -i 10 --down --no-setup archive/cloud/skypilot/vlabench_train.yaml \
  --env VLABENCH_TASK=mahjong --env DATASET=vlabench_mahjong \
  --env TRAIN_ARGS="--steps=5800 --save_freq=2900" \
  --env HUB_REPO=tc-huang/pi05_vlabench_mahjong --env HUB_PRIVATE=0
```

模型公開在 [tc-huang/pi05_vlabench_mahjong](https://huggingface.co/tc-huang/pi05_vlabench_mahjong)。`pi05_base` 基於 PaliGemma，是 Gemma 的 Model Derivative；依 [Gemma Terms of Use](https://ai.google.dev/gemma/terms) 3.1，每次推送都附上 `NOTICE` 檔，卡片標 `license: gemma` 並連到條款與 Prohibited Use Policy。評估的是 `main` 的 commit `2f4e82f930f6348c4f96879c6c3f510f39a60cad`。

**2. 評估前三格**（A40，約 1.5 小時，約 $1）

```sh
HF_TOKEN=... archive/cloud/skypilot/launch.sh -c vlabench-lerobot -i 15 --down \
  archive/cloud/skypilot/vlabench_eval.yaml --secret HF_TOKEN \
  --env LEROBOT_POLICY=tc-huang/pi05_vlabench_mahjong \
  --env LEROBOT_REVISION=2f4e82f930f6348c4f96879c6c3f510f39a60cad \
  --env PARALLEL=3 \
  --env CELLS="track_1_in_distribution:select_mahjong track_2_cross_category:select_mahjong track_3_common_sense:select_unique_type_mahjong"
rsync -a vlabench-lerobot:sky_workdir/outputs/vlabench/ outputs/vlabench/
```

這次實際是跑五格的預設 `CELLS`，再在 pod 上結束 track 4、6；只列前三格的 `CELLS` 得到同樣的三格。成功與否有隨機性（flow matching 的雜訊、MuJoCo），重跑的數字會在抽樣誤差內變動。

**3. 比較兩次評估**（本機，免費）

```sh
# success, intention, progress and steps per track
uv run scripts/vlabench/compare_runs.py \
  experiments/vlabench/results/pi05-primitive-10task_20261009_050502 \
  experiments/vlabench/results/pi05_vlabench_mahjong_20261009_110847
# the same episode from both runs, one row each (needs the videos in outputs/)
uv run scripts/vlabench/compare_runs.py \
  outputs/vlabench/pi05-primitive-10task_20261009_050502 \
  outputs/vlabench/pi05_vlabench_mahjong_20261009_110847 \
  --sheet track_1_in_distribution 0 --out episode0.png
```

**4. 資料裡的跳號**（本機，免費；第一次下載約 65 MB 的 frame 表格）

```sh
uv run scripts/vlabench/roll_wrap.py --out experiments/vlabench/results/roll_wrap.md
```

結果是決定性的，重跑應得到同一張表。

**5. 模型的 open-loop 檢查**（要 GPU 與 checkpoint；評估叢集 setup 後兩者都有）

```sh
# on the evaluation cluster, after its setup, with no evaluation running
ssh vlabench-lerobot
cd sky_workdir
export HF_TOKEN=...
PYTHONPATH=src uv run --no-dev --with msgpack python -m vlabench.open_loop \
  --policy tc-huang/pi05_vlabench_mahjong \
  --revision 2f4e82f930f6348c4f96879c6c3f510f39a60cad \
  --task "Pick up the mahjong of 4 sou" --out open_loop.json
```

不要和評估同時跑：多載一份模型會讓 50 GB 的 pod 記憶體不足（見上表）。`--seed` 固定 flow matching 的雜訊，同一台 GPU 上應可重現。

## 問題與未解的疑問

| 問題                                                                                    | 狀態                                                                                                                                                                                                               |
| --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 作者的 `DeltaActions` 不處理 euler 角的 ±π 接縫，roll（與麻將的 yaw）的訓練目標是雙峰的 | 已確認；這次的模型有 11.6% 的 chunk 把 roll 預測到兩峰之間。修法（把 delta 包回 (-π, π]）還沒做                                                                                                                    |
| 官方 checkpoint 有沒有受同樣的影響                                                      | 未知。它在 track 1 也只有 29%，失敗回合裡有沒有同樣的翻轉，還沒看影片、也沒量。量法：開 openpi 的 server 跑同樣的 open-loop 檢查                                                                                   |
| `src/vlabench/open_loop.py` 還沒在真正的 checkpoint 上跑過                              | 上面的 open-loop 數字來自評估時的臨時腳本（同樣的邏輯；整理後另加 pitch、yaw 與圓周距離的角度誤差）。整理後的腳本只用隨機權重的替身測過機制。要在 GPU 上跑一次（約 $0.5），把結果存成 `results/.../open_loop.json` |
| 官方資料集 `9846a2f` 的 episode 表，frame 範圍與 data 檔案位置除了 episode 0 都是錯的   | 訓練時在 `finetune_dataset.py` 從 frame 表格重建。線上 visualizer 的 state 與 action 曲線是否受影響，沒確認                                                                                                        |
| `select_mahjong` 的 seen 與 unseen 都是 `MAHJONGS[::2]`，只用 27 種牌裡的 14 種         | 已確認（見[為什麼只有 14 種牌](dataset_zh_hant.md#為什麼只有-14-種牌)）；`track_2_cross_category` 對麻將沒測到沒看過的牌，另外 13 種牌的表現無從得知。是否為筆誤，作者沒說明                                       |
| 訓練前就看到 roll、yaw 的範圍橫跨 ±π，作者的 stats 裡 roll delta 是 ±6.28               | 當時只當作要觀察 loss 的備註，沒有評估它對只用麻將、訓練量少的模型會有多大影響，也沒有在訓練前提出修法讓使用者選擇                                                                                                 |
| LeRobot 0.6.1 內建的 `--env.type=vlabench`                                              | 沒用來評估：prompt 會退回 task 名稱 `select_mahjong`、相機順序和作者不同、`reset()` 不換擺法、最多 500 步而不是 200                                                                                                |
| `vlabench_eval.yaml` 在新 pod 上 setup 會失敗                                           | 已修：import 檢查原本在下載 assets 之前                                                                                                                                                                            |
| `pre-commit run --all-files` 在 `check-added-large-files` 停住                          | 沒查原因，可能和 submodule 有關；改過的檔案都個別跑過 hook                                                                                                                                                         |
