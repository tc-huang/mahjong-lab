# ovphysx 上 8 個模型的錄影評估（2026-11-22 到 11-23）

`tc-huang-mahjong/` 底下 3 個 pi0.5 與 5 個 ACT 模型，在 ovphysx 上各評 84 回合，每回合都錄成公開資料集。這份紀錄只寫從資料集的 `meta/outcomes.jsonl`、`meta/eval_episodes.jsonl`、`meta/run.json` 與模型的 `train_config.json` 查得到的內容；評估當時沒有另外寫紀錄，所以費用、機器與失敗原因的分析都沒有。時間是本地時間（UTC+8）。

## 結論

1. **pi0.5 Rack7TwosFaces 30K：10 步 63/84（75.0 %），25 步 74/84（88.1 %）。** 失敗都是時間到，沒有推牌或掉落。
2. **pi0.5 Stand7TwosFaces 30K：10 步 21/84（25.0 %），25 步 32/84（38.1 %）。** 時間到最多（40、34）。
3. **pi0.5 Tray7TwosFaces 不切 `front_cam`（nosplit）30K：10 步 36/84（42.9 %），25 步 44/84（52.4 %）。** 同一份資料、切 `front_cam` 的 [split 30K](v1_pi05_tray07_ovphysx_zh_hant.md) 是 55/84 與 53/84。這兩組擺法相同，但不同模型之間沒有做配對檢定，這裡不下「切了比較好」的結論。
4. **ACT 單張紅中 200K（每步推論加 temporal ensembling）：** Reach1 80/84、Tray1 52/84、Rack1 84/84、Stand1 38/84、StandRack1 18/84。
5. **pi0.5 三個模型都是 25 步的成功數比 10 步高，** 但每組只有 84 回合，Wilson 區間有重疊，不能當成 25 步一定較好。

## 模型與訓練

都取自各模型 repo 的 `train_config.json`。評估用的 `main` 和最後一步的分支（pi0.5 `step-030000`、ACT `step-200000`）`.safetensors` 的雜湊相同，是同一份權重。

| 模型（`tc-huang-mahjong/` 底下）                                    | 資料集（`tc-huang-mahjong/` 底下）                                   | 設定                                                                                          |
| ------------------------------------------------------------------- | -------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `pi05_mahjong_v1_stand07_twos_ovphysx_detour_vary_off5_split_full`  | `mahjong_v1_stand07_twos_ovphysx_detour_vary_off5`                   | pi0.5 base 起，30K 步，batch 12，學習率 2.5e-5、cosine 30K，SigLIP 解凍，`front_cam` 切成兩半 |
| `pi05_mahjong_v1_rack07_twos_ovphysx_detour_vary_off5_split_full`   | `mahjong_v1_rack07_twos_ovphysx_detour_vary_off5`                    | 同上                                                                                          |
| `pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_nosplit_full` | `mahjong_v1_tray07_twos_ovphysx_detour_vary_off5`                    | 同上，但不切 `front_cam`（輸入只有 `front_cam` 與 `gripper_cam`）                             |
| `act_mahjong_v1_reach01_red`                                        | `mahjong_v1_reach01_red_ovphysx_perturb_off5_mirabilis-mac`          | ACT 從頭練，200K 步，batch 8，學習率 1e-5，chunk 100                                          |
| `act_mahjong_v1_tray01_red`                                         | `mahjong_v1_tray01_red_ovphysx_detour_vary_off5_mirabilis-mac`       | 同上                                                                                          |
| `act_mahjong_v1_rack01_red`                                         | `mahjong_v1_rack01_red_ovphysx_detour_vary_off5_mirabilis-mac`       | 同上                                                                                          |
| `act_mahjong_v1_stand01_red`                                        | `mahjong_v1_stand01_red_ovphysx_detour_vary_off5_mirabilis-mac`      | 同上                                                                                          |
| `act_mahjong_v1_stand_rack01_red`                                   | `mahjong_v1_stand_rack01_red_ovphysx_detour_vary_off5_mirabilis-mac` | 同上                                                                                          |

訓練的機器、時間與費用沒有紀錄。

## 評估

共同設定：`mahjong_lab.scripts.serve`，`--physics ovphysx`，14 個環境，84 回合，seed 1,000,000 起，`--start-offset-deg 5`，`--settle-steps 10`。

- **pi0.5：** commit `87e4c19`，`--device cuda:0`，`--eval-arg=--policy.n_action_steps=10` 或 `25`，`--policy.compile_model=false`。Stand7 與 Rack7 在 11-22 12:14 到 13:21 開始，nosplit 在 11-23 09:00 與 09:31 開始。
- **ACT：** commit `2f9fb92`，在 Mac 上 `--device cpu`、`--renderer mirabilis --mirabilis-quality mac`，11-22 12:01 到 13:47 開始。渲染器和 pi0.5 的評估不同，兩者的成績不能直接比較。`lerobot-eval` 那一端的參數沒有寫進 `meta/run.json`；本機的 `eval.log` 記的是 `n_action_steps` 1、`temporal_ensemble_coeff` 0.01，資料集名稱的 `chunkexec1` 指的就是這個。

| 模型                         | `n_action_steps` | 成功           | Wilson 95 % | 時間到 | 推牌 | 掉落 | 錄影                                                                                                                                                                                                      |
| ---------------------------- | ---------------- | -------------- | ----------- | ------ | ---- | ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| pi0.5 Stand7TwosFaces        | 10               | 21/84（25 %）  | 17.0–35.2 % | 40     | 15   | 8    | [`…_stand07_…_split_full_eval`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_stand07_twos_ovphysx_detour_vary_off5_split_full_eval)                                                   |
| pi0.5 Stand7TwosFaces        | 25               | 32/84（38 %）  | 28.4–48.8 % | 34     | 11   | 7    | [`…_stand07_…_split_full_eval_chunkexec25`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_stand07_twos_ovphysx_detour_vary_off5_split_full_eval_chunkexec25)                           |
| pi0.5 Rack7TwosFaces         | 10               | 63/84（75 %）  | 64.8–83.0 % | 21     | 0    | 0    | [`…_rack07_…_split_full_eval`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_rack07_twos_ovphysx_detour_vary_off5_split_full_eval)                                                     |
| pi0.5 Rack7TwosFaces         | 25               | 74/84（88 %）  | 79.5–93.4 % | 10     | 0    | 0    | [`…_rack07_…_split_full_eval_chunkexec25`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_rack07_twos_ovphysx_detour_vary_off5_split_full_eval_chunkexec25)                             |
| pi0.5 Tray7TwosFaces nosplit | 10               | 36/84（43 %）  | 32.8–53.5 % | 14     | 3    | 31   | [`…_tray07_…_nosplit_full_eval_step-030000`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_nosplit_full_eval_step-030000)                         |
| pi0.5 Tray7TwosFaces nosplit | 25               | 44/84（52 %）  | 41.8–62.7 % | 8      | 3    | 29   | [`…_tray07_…_nosplit_full_eval_step-030000_chunkexec25`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_nosplit_full_eval_step-030000_chunkexec25) |
| ACT Reach1RedFaces           | 1                | 80/84（95 %）  | 88.4–98.1 % | 3      | 1    | 0    | [`act_mahjong_v1_reach01_red_eval_chunkexec1`](https://huggingface.co/datasets/tc-huang-mahjong/act_mahjong_v1_reach01_red_eval_chunkexec1)                                                               |
| ACT Tray1RedFaces            | 1                | 52/84（62 %）  | 51.2–71.6 % | 18     | 0    | 14   | [`act_mahjong_v1_tray01_red_eval_chunkexec1`](https://huggingface.co/datasets/tc-huang-mahjong/act_mahjong_v1_tray01_red_eval_chunkexec1)                                                                 |
| ACT Rack1RedFaces            | 1                | 84/84（100 %） | 95.6–100 %  | 0      | 0    | 0    | [`act_mahjong_v1_rack01_red_eval_chunkexec1`](https://huggingface.co/datasets/tc-huang-mahjong/act_mahjong_v1_rack01_red_eval_chunkexec1)                                                                 |
| ACT Stand1RedFaces           | 1                | 38/84（45 %）  | 35.0–55.9 % | 39     | 0    | 7    | [`act_mahjong_v1_stand01_red_eval_chunkexec1`](https://huggingface.co/datasets/tc-huang-mahjong/act_mahjong_v1_stand01_red_eval_chunkexec1)                                                               |
| ACT StandRack1RedFaces       | 1                | 18/84（21 %）  | 14.0–31.3 % | 47     | 0    | 19   | [`act_mahjong_v1_stand_rack01_red_eval_chunkexec1`](https://huggingface.co/datasets/tc-huang-mahjong/act_mahjong_v1_stand_rack01_red_eval_chunkexec1)                                                     |

pi0.5 各牌面成功數（每種 12 回合，10 步 / 25 步）：

| 模型          | 二條   | 二萬    | 二筒   | 發     | 中     | 白板   | 東      |
| ------------- | ------ | ------- | ------ | ------ | ------ | ------ | ------- |
| Stand7        | 3 / 7  | 1 / 5   | 5 / 4  | 2 / 7  | 0 / 3  | 4 / 5  | 6 / 1   |
| Rack7         | 11 / 9 | 10 / 10 | 8 / 10 | 10 / 9 | 5 / 12 | 9 / 12 | 10 / 12 |
| Tray7 nosplit | 5 / 6  | 5 / 7   | 5 / 5  | 5 / 5  | 6 / 9  | 7 / 6  | 3 / 6   |

## 沒有的

- 失敗原因的分析（影片沒有逐回合看過）。
- 訓練與評估的機器、時間與費用。
- ACT 評估的 `n_action_steps` 只在本機 `eval.log` 裡，不在公開資料集。
- 這幾個模型都沒有測實機。
