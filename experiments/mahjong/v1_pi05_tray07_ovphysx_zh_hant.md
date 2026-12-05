# v1 Tray7TwosFaces：ovphysx 資料上的 pi0.5 30K（2026-11-03）

> **引用請用重評的數字。** 11-03 的評估（30K 53/84、20K 9/28）沒有公開逐回合結果。11-22 在 commit `87e4c19` 重評同一個 `step-030000`，每回合都錄成資料集：`n_action_steps` 10 是 55/84，25 是 53/84，見[重跑與 25 步](#重跑與-25-步11-22)。下面的結論與表格保留 11-03 當時的數字。

[StandRack7TwosFaces](v1_pi05_standrack07_ovphysx_zh_hant.md) 一直是 0，舊環境的 Tray 成績又只在舊引擎上驗證過，所以用同一套流程練 Tray，確認新環境與訓練流程本身可用。

## 結論

1. **30K 是 53/84（63 %），和舊環境 `vary_nodr` 的 57/84（68 %）水準相當。** 差 4 回合，在雜訊內；兩者環境與擺法不同，不能說誰比較好。
2. **新環境與流程可用。** 離目標最近的中位數 3.5 mm，最遠 21 mm，沒有推牌。StandRack 的失敗因此較可能來自 task 本身。
3. **主要失敗在夾起之後。** 掉落 17；時間到 14，其中 4 回合抬到約 45 mm 卻沒放進去，其餘幾乎沒抬起。
4. **20K 到 30K 進步很大：** 9/28（32 %）到 53/84（63 %）。20K 只有 28 回合，幅度不精確。

## 資料與訓練

| 項目 | 內容                                                                                                                                                                                                                                                                                        |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 資料 | [`tc-huang-mahjong/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5`](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5)，1,000 回合、208,317 幀；錄製見[這份紀錄](v1_tray07_twos_record_vast_ovphysx_zh_hant.md)                             |
| 設定 | `lerobot/pi05_base` 起，`SPLIT_FRONT_CAM=1`，SigLIP 解凍，batch 12，bf16 autocast，學習率預設，30K 步，約看過資料 1.73 遍                                                                                                                                                                   |
| 指令 | `vast.py --state train_tray30k launch ... --task cloud/jobs/train_pi05.yaml --env SPLIT_FRONT_CAM=1 -- --steps=30000 --batch_size=12 --save_freq=10000 --policy.scheduler_decay_steps=30000 --policy.freeze_vision_encoder=false`                                                           |
| 機器 | community，日本 RTX PRO 6000 S，$1.40/h，流量 $0.0013/GB；每秒 1.14 步                                                                                                                                                                                                                      |
| 時間 | 14:36 租下，`uv sync` 下載慢，約 15:05 開始練，22:37 完成                                                                                                                                                                                                                                   |
| 模型 | [`tc-huang-mahjong/pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_split_full`](https://huggingface.co/tc-huang-mahjong/pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_split_full) 的 `step-010000` 到 `step-030000`；完整狀態在 `..._split_full_resume` 的 `checkpoints/030000` |

和 `vary_nodr` 不同的有物理引擎、渲染、LeRobot 版本、方形切法與分位數設定。

## 評估

`cloud/jobs/eval.yaml`，`PHYSICS=ovphysx`，`TASK=tray`，14 個環境，`N_ACTION_STEPS=10`，`--settle-steps 10`，seed 1,000,000 起，`commit 4fea833`。

| Checkpoint | 成功          | 掉落 | 時間到 | 推牌 | 夾在手上 | 最近的中位數 | `eval_s` |
| ---------- | ------------- | ---- | ------ | ---- | -------- | ------------ | -------- |
| 20K        | 9/28（32 %）  | 3    | 13     | 3    | 12       | 14 mm        | 773      |
| 30K        | 53/84（63 %） | 17   | 14     | 0    | 74       | 3.5 mm       | 1088     |

30K 各批（每批 14 回合）成功 10、10、8、8、9、8。各牌（每種 12 回合）：發 10、二筒 10、白板 8、中 7、二條 6、二萬 6、東 6。

結果在本機 `mahjong-lab-main` checkout 的 `outputs/eval/tray_split_20k`、`tray_split_30k`，不在版控。

## 重跑與 25 步（11-22）

同一個 `step-030000`，在 vast.ai community 的 RTX PRO 5000（machine 149412）上用 `cloud/jobs/eval.yaml` 重評，`PHYSICS=ovphysx`、`--settle-steps 10`、seed 1,000,000 起 84 回合，程式 commit `87e4c19`，`N_ACTION_STEPS=10,25`，`RECORD=1` 把每回合錄成資料集公開上傳。

| `n_action_steps` | 成功          | 掉落 | 時間到 | 錄影                                                                                                                                                                                         |
| ---------------- | ------------- | ---- | ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 10               | 55/84（65 %） | 18   | 11     | [`…_split_full_eval_step-030000`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_split_full_eval_step-030000)                         |
| 25               | 53/84（63 %） | 27   | 4      | [`…_split_full_eval_step-030000_chunkexec25`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_split_full_eval_step-030000_chunkexec25) |

- **重現了：** 10 步 55/84，原本 53/84；84 個回合編號與原本相同，76 回合成功與否一樣，其中連失敗類型也一樣的有 70 回合。
- **25 步成功數相近，失敗型態不同：** 掉落從 18 增加到 27，時間到從 11 減到 4。
- 逐回合結果在本機 `outputs/eval/pi05_tray07_ovphysx_30k/n10`、`n25`，不在版控；完整影像在上表的資料集。

## 機器與費用

訓練約 $11，評估約 $0.45 與 $0.6。澳洲 machine 139338 兩次 ssh 被拒滿 5 分鐘，launcher 自動銷毀，共約 $0.2。訓練結束後主機停機但硬碟仍每小時約 $0.06，手動銷毀。

## 下一步

- 降低掉落：掉落是最大的失敗來源（重評 10 步 18 回合、25 步 27 回合），還沒看是夾得不穩還是放的時候掉。
- 實機 70 回合是 45/70，見 [ovphysx 30K 的實機 70 回合](v1_pi05_tray07_ovphysx_real_zh_hant.md)。
