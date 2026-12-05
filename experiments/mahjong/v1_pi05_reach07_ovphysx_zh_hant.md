# v1 Reach7TwosFaces：ovphysx 資料上的 pi0.5 30K 與評估（2026-11-16 到 11-22）

`Mahjong-Reach7TwosFaces-SO101-v1` 在 ovphysx 重錄的 1,000 回合上，從 `lerobot/pi05_base` 練 pi0.5。11-16 那一輪到 `--max-hours` 時只練到 20K；11-22 從 resume repo 的 20K 狀態接著練到 30K，學習率照原本 30K 的 cosine 排程，等於一次完整的 30K。20K 與 30K 都用 `n_action_steps` 10 和 25 評估，並把每回合錄成資料集公開。

## 結論

1. **30K：10 步 20/84（24 %，Wilson 95 % 16.0 到 33.9 %），25 步 28/84（33 %，24.2 到 43.9 %）。** 20K 是 20/84 和 17/84。
2. **主要失敗是指錯牌：** 30K 10 步 25 回合、25 步 33 回合停在別張牌上；另有時間到 36 和 20 回合。二萬 0 與 1、東 2 與 1，紅中、白板、二筒較好。
3. **比舊環境的 Reach 差很多：** [舊環境 twos 資料 30K](v1_pi05_reach07_twos_dart_zh_hant.md) 是 60/84。看過的資料不少（30K × 12 = 36 萬樣本，約 2.8 遍 127,271 幀），不像練得不夠。同一個新環境的 [Tray 30K](v1_pi05_tray07_ovphysx_zh_hant.md) 是 55/84（10 步），所以整套流程沒有壞；原因還沒查。
4. **續練的坑：** 20K 的 checkpoint 存的 optimizer `fused` 是 `None`，續練時 `train_lerobot.sh` 傳的 `--optimizer.fused=true` 讓型別不合而失敗（和 [freeze_b32](v1_pi05_tray07_ovphysx_zh_hant.md) 那次同一個問題）。把 resume repo 裡 `checkpoints/020000/training_state/optimizer_param_groups.json` 的 `fused` 改成 `true`（Hub commit `a1ffca58e8`）後續練成功。

## 資料與訓練

| 項目    | 內容                                                                                                                                                                                                                                                |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 資料    | [`tc-huang-mahjong/mahjong_v1_reach07_twos_ovphysx_perturb_off5`](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_reach07_twos_ovphysx_perturb_off5)，1,000 回合、127,271 幀                                                            |
| 設定    | `SPLIT_FRONT_CAM=1`，SigLIP 解凍，batch 12，bf16 autocast，`--steps=30000 --policy.scheduler_decay_steps=30000 --save_freq=10000`                                                                                                                   |
| 程式    | commit `87e4c19`（LeRobot main `38b975c5`），兩段都是                                                                                                                                                                                               |
| 第 1 段 | 11-16，vast.ai RTX PRO 6000 WS（紐約），`--max-hours 8.3` 到時停在 20K                                                                                                                                                                              |
| 第 2 段 | 11-22，vast.ai community RTX PRO 6000 WS（machine 42857，西班牙），`RESUME=1`，每秒 1.11 步，04:49 到 07:49                                                                                                                                         |
| 模型    | [`tc-huang-mahjong/pi05_mahjong_v1_reach07_twos_ovphysx_perturb_off5_split_full`](https://huggingface.co/tc-huang-mahjong/pi05_mahjong_v1_reach07_twos_ovphysx_perturb_off5_split_full)，`step-010000`、`step-020000`、`step-030000`，`main` 是 30K |

## 評估

`cloud/jobs/eval.yaml`，`TASK=reach`、`PHYSICS=ovphysx`、`SERVE_ARGS="--num-tiles 7 --settle-steps 10"`，14 個環境，seed 1,000,000 起 84 回合（每種牌 12 回合），起始偏移 5°，commit `87e4c19`，`RECORD=1`。vast.ai community RTX PRO 5000（machine 126901）。

| Checkpoint | `n_action_steps` | 成功 | 指錯牌 | 時間到 | 推牌 | 錄影                                                                                                                                                                           |
| ---------- | ---------------- | ---- | ------ | ------ | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 20K        | 10               | 20   | 18     | 43     | 3    | [`…_eval_step-020000`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_reach07_twos_ovphysx_perturb_off5_split_full_eval_step-020000)                         |
| 20K        | 25               | 17   | 30     | 22     | 15   | [`…_eval_step-020000_chunkexec25`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_reach07_twos_ovphysx_perturb_off5_split_full_eval_step-020000_chunkexec25) |
| 30K        | 10               | 20   | 25     | 36     | 3    | [`…_eval_step-030000`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_reach07_twos_ovphysx_perturb_off5_split_full_eval_step-030000)                         |
| 30K        | 25               | 28   | 33     | 20     | 3    | [`…_eval_step-030000_chunkexec25`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_reach07_twos_ovphysx_perturb_off5_split_full_eval_step-030000_chunkexec25) |

逐回合結果在本機 `outputs/eval/pi05_reach07_ovphysx_20k`、`_20k_n25`、`pi05_reach07_ovphysx_30k/n10`、`n25`，不在版控。

## 機器與費用

第 2 段訓練約 3.3 小時，約 $5；第一台德國主機 ssh 連不上被自動銷毀，第一次續練因 `fused` 失敗而重開，各約 $0.1。兩次評估各約 $0.5。

## 下一步

- 查指錯牌的原因：和舊環境資料比對渲染、牌面大小與 `front_cam` 分切後的畫面。
- 沒有測實機。
